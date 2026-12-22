"""The v3 UI server: lists v3 predictions (class maps), renders them and shows the 5-class legend.

Imports only ``landcover_v3``. Maps are addressed by their key under the ``predictions`` artifact
(``<run>/<tile>/<tile>_YYYYMM.tif``), never by an arbitrary path.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from landcover_v3 import plan as planner
from landcover_v3.config import Config, load_config, parse_month
from landcover_v3.features import MODES
from landcover_v3.grid import known_tiles
from landcover_v3.paths import V3_ROOT, artifact
from landcover_v3.runs import read_manifest
from landcover_v3.storage import read_all

from shapely.geometry import mapping, shape

from . import classes, classmap, compare, export, geo, jobs, polygons, render

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_BASEMAPS = Path(__file__).resolve().parents[2] / "configs" / "basemaps.json"
KEY_RE = re.compile(r"^(?P<run>[\w.\-]+)/(?P<tile>\w{5})/(?P=tile)_(?P<year>\d{4})(?P<month>\d{2})\.tif$")


def list_class_maps() -> list[dict]:
    out = []
    supported = known_tiles()
    for ref in artifact("predictions").list().objects:
        m = KEY_RE.match(ref.key)
        if m and m["tile"] in supported:
            out.append({"key": ref.key, "run": m["run"], "tile": m["tile"], "month": f"{m['year']}-{m['month']}"})
    return sorted(out, key=lambda e: (e["run"], e["tile"], e["month"]))


def jsonable(x):
    """Plans carry (year, month) tuples; make them JSON friendly as 'YYYY-MM'."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, tuple) and len(x) == 2 and all(isinstance(i, int) for i in x):
        return planner.fmt(x)
    if isinstance(x, (list, tuple)):
        return [jsonable(i) for i in x]
    return x


def load_basemaps() -> dict:
    path = Path(os.environ.get("LANDCOVER_V3_BASEMAPS", DEFAULT_BASEMAPS))
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"default": None, "basemaps": []}
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"{path.name}: not valid JSON ({e})")
    maps = cfg.get("basemaps", [])
    return {"default": cfg.get("default") or (maps[0]["id"] if maps else None), "basemaps": maps}


def _map_ref(key: str):
    match = KEY_RE.match(key)
    if not match:
        raise HTTPException(422, "not a v3 class-map key")
    if match["tile"] not in known_tiles():
        raise HTTPException(404, "class-map tile is not in the supported tile grid")
    ref = artifact("predictions", key)
    if not ref.exists():
        raise HTTPException(404, f"no class map {key}")
    return ref


MODE_INFO = {
    "single": "one composite: the map of month M",
    "seasonal": "anchor M plus the composites of M-3, M-6 and M-9",
    "yearly": "the 12 composites M-11..M (temporal statistics and NDVI seasonality)",
}


MAX_POLYGON_BYTES = 5_000_000
MAX_MAPS = 24
POLYGON_PROBLEM = "X-Polygon-Problem"
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _polygon_or_404(poly: str) -> tuple[dict, object]:
    """A registered statistics polygon: ``({id, name, area_m2}, WGS84 geometry)``; 404 for an unknown id."""
    try:
        stored = polygons.load(poly)
    except LookupError as e:
        raise HTTPException(404, str(e), headers={POLYGON_PROBLEM: "unknown"})
    geom = shape(stored["geometry"])
    return {"id": poly, "name": stored["name"], "area_m2": geo.geodesic_area_m2(geom)}, geom


def map_stats(ref, poly: str | None = None) -> dict:
    """Pixels per v3 class, nodata and classified total of one class map, optionally clipped to a polygon.

    Only the 5 v3 classes are counted; percentages are of what is shown.
    """
    info = None
    try:
        if poly is None:
            res = classmap.cached_count_classes(ref)
        else:
            info, geom = _polygon_or_404(poly)
            res = classmap.cached_count_classes_in_polygon(ref, geom, poly)
    except classmap.PolygonTooSmallError as e:
        raise HTTPException(422, str(e), headers={POLYGON_PROBLEM: "too-small"})
    except classmap.ClassMapError as e:
        raise HTTPException(422, str(e))
    counts = {c: n for c, n in res["counts"].items() if int(c) in classes.NAMES}
    out = {**res, "counts": counts, "total": int(sum(counts.values()))}
    if info is not None:
        out |= {"coverage": out["total"] / res["polygon_pixels"], "polygon": info}
    return out


def map_side(key: str) -> dict:
    """One side of a comparison: a class map addressed by its key, with the 5-class legend."""
    ref = _map_ref(key)
    m = KEY_RE.match(key)
    year, month = int(m["year"]), int(m["month"])
    return {"ref": ref, "legend": classes.legend(), "model": m["run"], "job": m["run"], "area": m["tile"],
            "ym": (year, month), "label": f"{MONTH_ABBR[month - 1]} {year}", "file": ref.name}


def compare_pair(a: str, b: str, poly: str | None = None) -> tuple[dict, list[dict]]:
    info = geom = None
    if poly is not None:
        info, geom = _polygon_or_404(poly)
    sides = [map_side(a), map_side(b)]
    stats = [map_stats(s["ref"], poly) for s in sides]
    try:
        with read_all([sides[0]["ref"], sides[1]["ref"]]) as (pa, pb):
            tr = classmap.transition_matrix(pa, pb, mask=geom)
    except classmap.PolygonTooSmallError as e:
        raise HTTPException(422, str(e), headers={POLYGON_PROBLEM: "too-small"})
    except classmap.ClassMapError as e:
        raise HTTPException(422, str(e))
    if tr["available"]:
        keep = [i for i, c in enumerate(tr["codes"]) if c in classes.NAMES]      # only the 5 classes
        matrix = [[tr["matrix"][i][j] for j in keep] for i in keep]
        total = sum(map(sum, matrix))
        tr = {**tr, "codes": [tr["codes"][i] for i in keep], "matrix": matrix,
              "excluded": tr["excluded"] + tr["total"] - total, "total": total}
        tr["top"] = classmap.top_changes(tr["codes"], tr["matrix"])
    side = lambda i: {k: sides[i][k] for k in ("label", "job", "model", "file")} | stats[i]    # noqa: E731
    warns = compare.warnings(sides[0]["model"], sides[1]["model"], sides[0]["legend"], sides[1]["legend"])
    if info is not None:
        warns += compare.coverage_warnings(stats[0], stats[1], sides[0]["label"], sides[1]["label"])
    result = {"transitions": tr, "from": side(0), "to": side(1),
              "classes": compare.class_table(stats[0], stats[1], sides[0]["legend"], sides[1]["legend"]),
              "warnings": warns}
    if info is not None:
        result["polygon"] = info
    return result, sides


class JobRequest(BaseModel):
    tile: str
    month: str
    mode: str
    run: str


def load_cfg() -> Config:
    path = Path(os.environ.get("LANDCOVER_V3_CONFIG", V3_ROOT / "configs" / "v3.yaml"))
    try:
        return load_config(path)
    except Exception as e:
        raise HTTPException(500, f"config {path.name}: {e}")


def list_models(mode: str | None = None) -> list[dict]:
    out = []
    for ref in artifact("runs").list(delimiter=True).prefixes:
        try:
            man = read_manifest(artifact("runs", ref.key.strip("/")))
        except Exception:
            continue
        if mode in (None, man.get("mode")):
            out.append({"run": ref.key.strip("/").rsplit("/", 1)[-1], "mode": man.get("mode")})
    return sorted(out, key=lambda r: r["run"])


def validated_plan(req: JobRequest) -> dict:
    cfg = load_cfg()
    if req.mode not in MODES:
        raise HTTPException(422, f"unknown mode {req.mode!r}")
    if req.tile not in cfg.tiles.all:
        raise HTTPException(422, f"{req.tile} is not a tile of the config")
    try:
        year, month = parse_month(req.month)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not re.fullmatch(r"[\w.\-]+", req.run) or not (artifact("runs", req.run) / "manifest.json").exists():
        raise HTTPException(404, f"no model {req.run}")
    found = read_manifest(artifact("runs", req.run)).get("mode")
    if found != req.mode:
        raise HTTPException(422, f"model {req.run} is a {found!r} model, not {req.mode!r}")
    return planner.plan_job(req.tile, year, month, req.mode, req.run)


def create_app(runner: jobs.JobRunner | None = None) -> FastAPI:
    app = FastAPI(title="landcover v3 UI")
    runner = runner or jobs.JobRunner()

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "v3"}

    @app.get("/api/legend")
    def legend():
        return classes.legend()

    @app.get("/api/basemaps")
    def basemaps():
        return load_basemaps()

    @app.get("/api/modes")
    def modes():
        return [{"id": m, "description": MODE_INFO[m]} for m in MODES]

    @app.get("/api/config")
    def config():
        cfg = load_cfg()
        return {"tiles": cfg.tiles.all, "window": {"start": cfg.window.start, "end": cfg.window.end}}

    @app.get("/api/models")
    def models(mode: str | None = None):
        return list_models(mode)

    @app.post("/api/plan")
    def plan(req: JobRequest):
        return jsonable(validated_plan(req))

    @app.post("/api/jobs")
    def start_job(req: JobRequest):
        plan_ = validated_plan(req)
        return jsonable(runner.submit(load_cfg(), plan_))

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = runner.get(job_id)
        if j is None:
            raise HTTPException(404, "no such job")
        return jsonable(j)

    @app.get("/api/class-maps")
    def class_maps():
        return list_class_maps()

    @app.get("/api/class-maps/viewer")
    def viewer(map: str):
        ref = _map_ref(map)
        try:
            with ref.read() as local:
                bounds = render.bounds_latlng(local)
        except Exception as e:
            raise HTTPException(422, f"{ref.name}: {e}")
        return {"key": map, "name": ref.name, "bounds": bounds, "legend": classes.legend()}

    @app.get("/api/class-maps/render.png")
    def render_map(map: str, hide: str | None = None):
        ref = _map_ref(map)
        try:
            png = render.render_png(ref, render.parse_hidden(hide))
        except render.RenderError as e:
            raise HTTPException(422, str(e))
        return FileResponse(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/class-maps/inspect")
    def inspect(map: str, lat: float, lng: float):
        ref = _map_ref(map)
        try:
            with ref.read() as local:
                return render.inspect(local, lat, lng)
        except render.RenderError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/stats-polygon")
    async def register_stats_polygon(request: Request):
        """Register the single polygon that clips statistics. Body: ``{geojson, filename}``."""
        raw = await request.body()
        if len(raw) > MAX_POLYGON_BYTES + 4096:
            raise HTTPException(413, "file is too large (5 MB at most)")
        try:
            body = json.loads(raw)
        except ValueError:
            raise HTTPException(422, "invalid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("geojson"), dict):
            raise HTTPException(422, "missing 'geojson'")
        filename = body.get("filename")
        try:
            sp = geo.parse_single_polygon(body["geojson"], filename if isinstance(filename, str) else None)
        except geo.AoiError as e:
            raise HTTPException(422, str(e))
        pid = polygons.register(sp.geometry, sp.name)
        feature = {"type": "Feature", "properties": {"name": sp.name}, "geometry": mapping(sp.geometry)}
        return {"id": pid, "name": sp.name, "geojson": feature, "area_m2": geo.geodesic_area_m2(sp.geometry),
                "warnings": sp.warnings}

    @app.get("/api/class-maps/stats")
    def stats(map: str, poly: str | None = None):
        """Pixels per class (5 v3 classes), nodata and classified total; clipped to ``poly`` when given."""
        return map_stats(_map_ref(map), poly)

    @app.get("/api/compare")
    def compare_maps(a: str, b: str, poly: str | None = None):
        """Per-class comparison of two class maps (``a`` is From), optionally inside a registered polygon."""
        return compare_pair(a, b, poly)[0]

    def _file_ym(side: dict) -> str:
        return f"{side['ym'][0]}{side['ym'][1]:02d}"

    def _download(data: bytes, media: str, name: str) -> Response:
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"',
                                                         "Access-Control-Expose-Headers": "Content-Disposition"})

    @app.get("/api/export/excel")
    def export_excel(a: str, b: str, m: list[str] = Query(default=[]), how: str = "rule", note: str = "",
                     poly: str | None = None):
        """Workbook for the From/To pair plus the time series of every loaded map ``m``, on the 5 classes."""
        if how not in export.HOW:
            raise HTTPException(422, "how must be 'rule' or 'hand'")
        if len(m) > MAX_MAPS:
            raise HTTPException(422, f"at most {MAX_MAPS} class maps can be exported together")
        result, sides = compare_pair(a, b, poly)
        loaded = []
        for key in dict.fromkeys([a, b, *m]):
            side = sides[0] if key == a else sides[1] if key == b else map_side(key)
            if side["area"] != sides[0]["area"]:
                raise HTTPException(422, "class maps of different tiles cannot be exported together")
            st = map_stats(side["ref"], poly)
            loaded.append({"label": side["label"], "job": side["job"], "total": st["total"], "nodata": st["nodata"],
                           "ym": side["ym"],
                           **({"coverage": st["coverage"], "pixel_area_m2": st["pixel_area_m2"]} if poly else {}),
                           "classes": [{"code": c, "name": classes.NAMES[c], "pixels": n,
                                        "pct": n / st["total"] * 100 if st["total"] else 0.0}
                                       for c, n in sorted((int(k), v) for k, v in st["counts"].items())]})
        loaded.sort(key=lambda x: (x["ym"], x["job"]))
        info = {"area": sides[0]["area"], "how": how, "note": note[:500], "loaded": loaded}
        if poly:
            p = result["polygon"]
            info["polygon"] = {"name": p["name"], "area_m2": p["area_m2"], "geojson": polygons.load(p["id"])["geometry"]}
        name = export.file_name(sides[0]["area"], _file_ym(sides[0]), _file_ym(sides[1]), info.get("polygon", {}).get("name"))
        return _download(export.build_workbook(info, loaded, result),
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", name)

    def _chart(kind: str, build, a: str, b: str, poly: str | None) -> Response:
        result, sides = compare_pair(a, b, poly)
        info = {"area": sides[0]["area"]} | ({"polygon": {"name": result["polygon"]["name"]}} if "polygon" in result else {})
        try:
            data = build(info, result)
        except ValueError as e:
            raise HTTPException(422, f"No {kind} chart: {e}")
        name = export.chart_file_name(kind, sides[0]["area"], _file_ym(sides[0]), _file_ym(sides[1]),
                                      result.get("polygon", {}).get("name"))
        return _download(data, "image/png", name)

    @app.get("/api/export/bar")
    def export_bar(a: str, b: str, poly: str | None = None):
        return _chart("bars", export.build_bar_chart, a, b, poly)

    @app.get("/api/export/flow")
    def export_flow(a: str, b: str, poly: str | None = None):
        return _chart("flow", export.build_flow_chart, a, b, poly)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    class _Revalidated(StaticFiles):
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    app.mount("/static", _Revalidated(directory=STATIC_DIR), name="static")
    return app


app = create_app()
