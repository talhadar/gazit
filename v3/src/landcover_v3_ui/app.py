"""The v3 UI server: lists v3 predictions (class maps), renders them and shows the 5-class legend.

Imports only ``landcover_v3``. Maps are addressed by their key under the ``predictions`` artifact
(``<run>/<tile>/<tile>_YYYYMM.tif``), never by an arbitrary path.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from landcover_v3 import plan as planner
from landcover_v3.config import Config, load_config, parse_month
from landcover_v3.features import MODES
from landcover_v3.paths import V3_ROOT, artifact
from landcover_v3.runs import read_manifest

from . import classes, jobs, render

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_BASEMAPS = Path(__file__).resolve().parents[2] / "configs" / "basemaps.json"
KEY_RE = re.compile(r"^(?P<run>[\w.\-]+)/(?P<tile>\w{5})/(?P=tile)_(?P<year>\d{4})(?P<month>\d{2})\.tif$")


def list_class_maps() -> list[dict]:
    out = []
    for ref in artifact("predictions").list().objects:
        m = KEY_RE.match(ref.key)
        if m:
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
    if not KEY_RE.match(key):
        raise HTTPException(422, "not a v3 class-map key")
    ref = artifact("predictions", key)
    if not ref.exists():
        raise HTTPException(404, f"no class map {key}")
    return ref


MODE_INFO = {
    "single": "one composite: the map of month M",
    "seasonal": "anchor M plus the composites of M-3, M-6 and M-9",
    "yearly": "the 12 composites M-11..M (temporal statistics and NDVI seasonality)",
}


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
