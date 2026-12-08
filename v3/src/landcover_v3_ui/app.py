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

from landcover_v3.paths import artifact

from . import classes, render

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


def create_app() -> FastAPI:
    app = FastAPI(title="landcover v3 UI")

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "v3"}

    @app.get("/api/legend")
    def legend():
        return classes.legend()

    @app.get("/api/basemaps")
    def basemaps():
        return load_basemaps()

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
