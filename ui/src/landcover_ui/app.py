"""FastAPI backend: serves the page, the tile grid and basemap config, and turns an area + dates into a plan.

The planning logic itself lives in ``landcover.aoi`` (pure geometry, no network); this module only validates
requests and shapes responses. Job routes are added in a later phase.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from rasterio.errors import RasterioError
from shapely.geometry import mapping, shape

from landcover import classmap_store, urban_greenery
from landcover.classify_month import CLASSMAP_VERSION
from landcover.storage import Ref, read_all
from landcover.aoi import (GRID_PATH, AoiError, build_plan, check_every_months, geodesic_area_m2, parse_aoi,
                           parse_single_polygon)

from . import settings
from . import classmap
from . import compare
from . import export
from . import fsbrowse, s3browse
from . import imagery
from . import pairing
from . import picker
from . import polygons
from . import places
from . import rasters
from . import render
from .access import CredentialCheck, list_profiles
from .jobs import JobError, JobQueue, JobRunner, JobStore
from .models import latest_model, list_models

log = logging.getLogger("landcover_ui.app")

STATIC_DIR = Path(__file__).parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASEMAPS = REPO_ROOT / "configs" / "basemaps.json"
CONFIRM_ABOVE = 20  # composites to build before the UI asks for confirmation
MAX_BODY_BYTES = 25 * 1024 * 1024
POLYGON_PROBLEM = "X-Polygon-Problem"    # response header: "unknown" or "too-small" when the polygon is the cause
MAX_POLYGON_BYTES = 5 * 1024 * 1024   # a polygon file for the statistics clip
POLYGON_ENVELOPE_BYTES = 4096         # the request's JSON wrapper and file name, on top of the file itself
MAX_MAPS = 120       # class maps loaded into the viewer at once


def pipeline_config() -> Path:
    return Path(os.environ.get("LANDCOVER_CONFIG", REPO_ROOT / "configs" / "v1.yaml"))


def model_config() -> Path:
    return Path(os.environ.get("LANDCOVER_MODEL_CONFIG", REPO_ROOT / "v2" / "configs" / "single.yaml"))


def seasonal_config() -> Path:
    """The config a seasonal model was trained with (needed to predict with it)."""
    return Path(os.environ.get("LANDCOVER_SEASONAL_CONFIG", REPO_ROOT / "v2" / "configs" / "seasonal.yaml"))


def builtup_config() -> Path:
    return Path(os.environ.get("LANDCOVER_BUILTUP_CONFIG", REPO_ROOT / "v2" / "configs" / "builtup.yaml"))


def keep_composites_default() -> bool:
    """``LANDCOVER_KEEP_COMPOSITES``: keep downloaded composites (about 1.2 GB per tile-month) after a month is
    classified. Off by default: they are deleted. A request body may still set ``keep_composites`` itself."""
    return os.environ.get("LANDCOVER_KEEP_COMPOSITES", "").strip().lower() in ("1", "true", "yes", "on")


def results_dir_default() -> str | None:
    """``LANDCOVER_RESULTS_DIR``: parent folder (absolute path or s3:// URI) for new jobs' results; unset means the
    jobs location. A request body may still set ``output_dir`` itself."""
    return os.environ.get("LANDCOVER_RESULTS_DIR", "").strip() or None


def basemaps_path() -> Path:
    return Path(os.environ.get("LANDCOVER_BASEMAPS", DEFAULT_BASEMAPS))


def load_basemaps(path: Path | None = None) -> dict:
    """Read the basemap list. Re-read on every request so a config edit needs no restart."""
    path = path or basemaps_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"default": None, "basemaps": []}
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"{path.name}: not valid JSON ({e})")
    maps = cfg.get("basemaps", [])
    for m in maps:
        if not {"id", "name", "url"} <= set(m):
            raise HTTPException(500, f"{path.name}: every basemap needs id, name and url")
    return {"default": cfg.get("default") or (maps[0]["id"] if maps else None), "basemaps": maps}


def _json_body(obj: Any) -> dict:
    if not isinstance(obj, dict):
        raise HTTPException(422, "request body must be a JSON object")
    return obj


class Services:
    """Job store, runner, queue and credential check; built on first use so importing the app touches no disk."""

    def __init__(self, executor=None, checker=None, jobs_root: Path | None = None):
        self._executor, self._checker, self._jobs_root = executor, checker, jobs_root
        self._lock = threading.Lock()
        self._built = False
        self._started = False

    def get(self) -> "Services":
        with self._lock:
            if not self._built:
                self.store = JobStore(self._jobs_root)
                kw = {"executor": self._executor} if self._executor else {}
                self.runner = JobRunner(self.store, **kw)
                self.queue = JobQueue(self.runner)
                self.creds = CredentialCheck(self._checker) if self._checker else CredentialCheck()
                self._built = True
        return self

    def start(self) -> None:
        self.get()
        with self._lock:
            if not self._started:
                self.queue.start()      # marks jobs a previous server left running as interrupted
                self._started = True

    def stop(self) -> None:
        with self._lock:
            started, self._started = self._started, False
        if started:
            self.queue.stop()


def create_app(services: Services | None = None) -> FastAPI:
    svc = services or Services()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc.start()
        yield
        svc.stop()

    app = FastAPI(title="landcover UI", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json",
                  lifespan=lifespan)
    app.state.services = svc
    grid_bytes = GRID_PATH.read_bytes()

    @app.exception_handler(AoiError)
    async def aoi_error(_: Request, exc: AoiError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.get("/api/health")
    def health():
        return {"ok": True, "confirm_above": CONFIRM_ABOVE, "today": date.today().isoformat()}

    @app.get("/api/grid")
    def grid():
        return Response(grid_bytes, media_type="application/geo+json",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/basemaps")
    def basemaps():
        return load_basemaps()

    @app.exception_handler(places.PlacesError)
    async def places_error(_: Request, exc: places.PlacesError):
        return JSONResponse({"detail": exc.message}, status_code=503)

    @app.get("/api/places/search")
    def places_search(q: str = Query("", max_length=200)):
        return {"candidates": places.search(q)}

    @app.get("/api/places/boundary/{osm_ref}")
    def places_boundary(osm_ref: str):
        try:
            return places.boundary(osm_ref)
        except ValueError:
            raise HTTPException(422, "bad OSM reference")
        except LookupError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/aoi")
    async def normalise_aoi(request: Request):
        """Any GeoJSON shape -> one WGS84 polygon feature plus warnings. 422 with a message if unusable."""
        if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
            raise HTTPException(413, "file is too large")
        try:
            obj = await request.json()
        except ValueError:
            raise AoiError("not valid JSON")
        aoi = parse_aoi(_json_body(obj) if isinstance(obj, dict) else {"type": "_invalid"})
        return {"aoi": aoi.geojson(), "bbox": list(aoi.geometry.bounds), "warnings": aoi.warnings}

    @app.post("/api/stats-polygon")
    async def register_stats_polygon(request: Request):
        """Register the single polygon that clips the statistics. Body: ``{geojson, filename}``.

        Stores the normalised WGS84 geometry under a content-hash id (idempotent, survives a restart).
        """
        raw = await request.body()
        if len(raw) > MAX_POLYGON_BYTES + POLYGON_ENVELOPE_BYTES:
            raise HTTPException(413, "file is too large (5 MB at most)")
        try:
            body = json.loads(raw)
        except ValueError:
            raise AoiError("invalid JSON")
        body = _json_body(body)
        if not isinstance(body.get("geojson"), dict):
            raise HTTPException(422, "missing 'geojson'")
        filename = body.get("filename")
        sp = parse_single_polygon(body["geojson"], filename if isinstance(filename, str) else None)
        pid = polygons.register(sp.geometry, sp.name)
        feature = {"type": "Feature", "properties": {"name": sp.name}, "geometry": mapping(sp.geometry)}
        return {"id": pid, "name": sp.name, "geojson": feature, "area_m2": geodesic_area_m2(sp.geometry),
                "warnings": sp.warnings}

    def _plan_for(aoi, body: dict, found: dict | None) -> dict:
        end = body.get("end")
        if not end or not isinstance(end, str):
            raise AoiError("pick an end month")
        start = body.get("start") or None
        if start is not None and not isinstance(start, str):
            raise AoiError("start must be a YYYY-MM string")
        every = body.get("every_months", 1)
        try:
            check_every_months(every)
        except AoiError as e:
            raise HTTPException(422, str(e))
        yearly = (found or {}).get("kind") == "yearly"
        offsets = list(range(1, 12)) if yearly else (found or {}).get("lag_offsets") or None
        p = build_plan(aoi, end, every, start=start, name=body.get("name") or None, lag_offsets=offsets)
        p = _mark_reused(p, aoi, found, urban=yearly and bool(body.get("urban_greenery")))
        if yearly:
            p["model_kind"] = "yearly"
            p["summary_text"] = p["summary_text"].replace("lag composites", "additional window composites")
        return p

    def _mark_reused(p: dict, aoi, found: dict | None, urban: bool = False) -> dict:
        """Mark the past months the class map store already holds for this polygon and the latest model.

        Their composites leave ``to_build`` (and ``cached``) and show as ``reused``. The plan is a preview: the job
        runner decides again, month by month, when it runs. No model or an unreadable store means nothing is reused.
        With ``urban`` only months stored with the urban greenery cleanup count.
        """
        summary = p["summary"]
        past = [m for m in p["months"] if not m["future"]]
        summary["months"], summary["reused_months"] = len(past), 0
        entry = None
        if found:
            refine = None if found.get("kind") == "yearly" else (found["refinement"] or {}).get("run")
            try:
                entry = classmap_store.entry_ref(aoi.geometry, found["run"], refine, CLASSMAP_VERSION,
                                                 urban_greenery.VARIANT if urban else None)
            except Exception as e:      # reuse is an optimisation: a broken store never blocks planning
                log.warning("class map store unavailable for the plan: %s", e)
        reused = set()
        for m in past:
            try:
                if entry is not None and classmap_store.is_complete(entry, m["year"], m["month"]):
                    reused.add((m["year"], m["month"]))
            except Exception as e:
                log.warning("class map store lookup failed: %s", e)
                break
        for m in p["months"]:
            m["reused"] = (m["year"], m["month"]) in reused
        if not reused:
            return p
        for c in p["composites"]:
            # a seasonal composite is reused only when every month that needs it (as anchor or lag) is
            users = [(y, m) for y, m in map(tuple, c.get("needed_by", []))]
            if "anchor" in c.get("roles", ["anchor"]):
                users.append((c["year"], c["month"]))
            if users and all(u in reused for u in users):
                c["status"] = "reused"
        count = lambda st: sum(c["status"] == st for c in p["composites"])
        summary.update(cached=count("cached"), to_build=count("to_download"), reused_months=len(reused))
        if "lag_composites" in summary:
            lag = [c for c in p["composites"] if "lag" in c.get("roles", [])]
            summary.update(lag_composites=len(lag), lag_cached=sum(c["status"] == "cached" for c in lag),
                           lag_to_build=sum(c["status"] == "to_download" for c in lag),
                           lag_reused=sum(c["status"] == "reused" for c in lag))
        line = f"{summary['composites']} composites, {summary['cached']} cached, {summary['to_build']} to build"
        line += f", {len(reused)} of {len(past)} months reused"
        if summary["future"]:
            line += f", {summary['future']} in the future (skipped)"
        p["summary_text"] = line
        return p

    def _chosen_model(body: dict) -> dict | None:
        """The stage-1 model the body picks by run id (``model``); the newest when it names none. Only offered models
        can be picked, so a client can never point a job at an arbitrary run or path."""
        want = body.get("model")
        if want is None:
            return latest_model()
        found = next((m for m in list_models() if isinstance(want, str) and m["id"] == want), None)
        if found is None:
            raise HTTPException(422, f"unknown model {want!r}: pick one the model list offers")
        return found

    @app.post("/api/plan")
    async def plan(request: Request):
        """Tile-by-month plan for a normalised area and a date range."""
        body = _json_body(await request.json())
        if "aoi" not in body:
            raise HTTPException(422, "missing 'aoi'")
        aoi = parse_aoi(body["aoi"])
        p = _plan_for(aoi, body, _chosen_model(body))
        p["needs_confirmation"] = p["summary"]["to_build"] > CONFIRM_ABOVE
        p["confirm_above"] = CONFIRM_ABOVE
        return p

    # ------------------------------------------------------------------ models, profiles, credentials
    @app.get("/api/models")
    def models():
        return {"models": list_models()}

    @app.get("/api/models/latest")
    def models_latest():
        return {"model": latest_model()}

    @app.get("/api/profiles")
    def profiles():
        return list_profiles()

    @app.post("/api/credentials/check")
    async def credentials_check(request: Request):
        body = _json_body(await request.json())
        profile = body.get("profile") or None
        if profile is not None and (not isinstance(profile, str) or profile not in list_profiles()["profiles"]):
            raise HTTPException(422, "unknown credential profile")
        return svc.get().creds.check(profile, fresh=True)

    # ------------------------------------------------------------------ jobs
    def _job_view(job: dict, queue: JobQueue) -> dict:
        job = dict(job)
        job.pop("plan", None)
        job["queue_position"] = queue.position(job["id"])
        out = queue.store.results_dir(job)
        job["output_dir"] = queue.store.location_str(out)
        lp = out.local_path()
        job["output_exists"] = lp.is_dir() if lp is not None else bool(out.list().objects)
        return job

    def _results_path(job: dict) -> Ref:
        """A job's results folder, local or on S3."""
        return svc.get().store.results_dir(job)

    def _ref_str(ref: Ref) -> str:
        """What the browser sends back to open this file: the path for local files, the URI for S3."""
        lp = ref.local_path()
        return str(lp) if lp is not None else ref.uri

    def _version(ref: Ref, model: dict | None = None) -> int | str:
        """Cache-busting version for the source and its display policy."""
        try:
            version = int(rasters.identity(ref)[:8], 16)
        except FileNotFoundError:
            version = 0
        return f"{version}-yearly" if (model or {}).get("kind") == "yearly" else version

    def _settings_path() -> Path:
        """Beside the jobs folder when it is local, else in the local cache area."""
        lr = svc.get().store.local_root
        if lr is not None:
            return lr.parent / "ui_settings.json"
        from landcover.paths import storage
        return storage().resolved_cache_root / "ui_settings.json"

    def _default_location() -> str:
        """Where results go by default: the jobs location (a path when local, else its s3:// URI)."""
        return svc.get().store.location_str(svc.get().store.root)

    def _default_parent() -> Path:
        """The local data folder offered as a shortcut in the folder browser."""
        lr = svc.get().store.local_root
        return lr.resolve() if lr is not None else Path.home()

    @app.get("/api/settings")
    def get_settings():
        """The last custom results folder (or null) and the default location the form shows."""
        return {"last_output_parent": settings.read_last_output_parent(_settings_path()),
                "default_output_parent": _default_location(), "s3_bucket": _s3_bucket()}

    def _s3_bucket() -> str | None:
        from landcover.paths import storage
        return s3browse.configured_bucket(storage())

    # ------------------------------------------------------------------ folder browser (local clients only)
    def _local_only(request: Request) -> None:
        if not fsbrowse.is_loopback(request.client.host if request.client else None):
            raise HTTPException(403, "folder browsing is only available from this machine")

    @app.get("/api/fs/dirs")
    def fs_dirs(request: Request, path: str | None = None):
        """Subfolders of ``path`` (default: home) plus shortcuts. An unreadable folder comes back as ``error``."""
        _local_only(request)
        try:
            return fsbrowse.list_dirs(path, _default_parent())
        except fsbrowse.FsError as e:
            raise HTTPException(e.status, e.message)

    @app.post("/api/fs/mkdir")
    async def fs_mkdir(request: Request):
        _local_only(request)
        body = _json_body(await request.json())
        try:
            return {"path": fsbrowse.make_dir(body.get("parent"), body.get("name"))}
        except fsbrowse.FsError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/api/s3/dirs")
    def s3_dirs(request: Request, prefix: str | None = None):
        """Child prefixes of ``prefix`` in the configured bucket. A listing failure comes back as ``error``."""
        _local_only(request)
        from landcover.paths import storage
        try:
            return s3browse.list_prefixes(storage(), prefix)
        except fsbrowse.FsError as e:
            raise HTTPException(e.status, e.message)

    @app.post("/api/s3/mkdir")
    async def s3_mkdir(request: Request):
        """'New folder' on S3: validates the name and returns the implicit prefix; nothing is written."""
        _local_only(request)
        body = _json_body(await request.json())
        from landcover.paths import storage
        try:
            return s3browse.new_prefix(storage(), body.get("prefix"), body.get("name"))
        except fsbrowse.FsError as e:
            raise HTTPException(e.status, e.message)

    @app.post("/api/jobs")
    async def create_job(request: Request):
        """Queue a job. The plan is recomputed here from the area and dates, so a job never runs on a stale one."""
        s = svc.get()
        body = _json_body(await request.json())
        if "aoi" not in body:
            raise HTTPException(422, "missing 'aoi'")
        # The server resolves the chosen model (default: newest) and pins it in the job record; "refine" in the
        # body is ignored: a model's refinement is its own newest stage-2 child.
        found = _chosen_model(body)
        if not found:
            raise HTTPException(422, "No trained model found")
        refinement = found["refinement"]
        refine = bool(refinement) and found.get("kind") != "yearly"
        urban = bool(body.get("urban_greenery"))
        if urban and found.get("kind") != "yearly":
            raise HTTPException(422, "treating urban greenery as landscape needs a yearly model")
        model = {"id": found["id"], "run": found["run"], "config": str(model_config()),
                 "classes": found["classes"]}
        if found.get("kind") == "yearly":
            model.update(kind="yearly", config=str(pipeline_config()))
        elif found.get("lag_offsets"):
            model.update(kind="seasonal", lag_offsets=found["lag_offsets"], config=str(seasonal_config()))
        if refine:
            model.update(refine_run=refinement["run"], refine_id=refinement["id"],
                         builtup_config=str(builtup_config()))
        aoi = parse_aoi(body["aoi"])
        plan = _plan_for(aoi, body, found)
        plan["date_from"], plan["date_to"] = plan["start"], plan["end"]
        summary = plan["summary"]
        if not plan["tiles"]["selected"]:
            raise AoiError("nothing to build: the area does not overlap any supported tile")
        if summary["composites"] == 0:
            raise AoiError("nothing to build: no sampled month is in the past (or the end is before the first sample)")
        if summary["to_build"] > CONFIRM_ABOVE and not body.get("confirmed"):
            raise HTTPException(409, f"{summary['to_build']} composites to build is more than {CONFIRM_ABOVE}: "
                                     f"confirm first")

        profile = body.get("profile") or None
        if profile is not None and profile not in list_profiles()["profiles"]:
            raise HTTPException(422, "unknown credential profile")
        if summary["to_build"] > 0:      # fail now, not on the first download of a multi-hour job
            chk = s.creds.check(profile, fresh=True)
            if not chk["ok"]:
                raise HTTPException(422, f"credentials: {chk['message']}")

        out_raw = body["output_dir"] if "output_dir" in body else results_dir_default()
        if out_raw is not None and not isinstance(out_raw, str):
            raise HTTPException(422, "output_dir must be a folder path")
        out_parent = (out_raw or "").strip() or None
        if out_parent and (out_parent.rstrip("/") == _default_location().rstrip("/") or
                           (not out_parent.startswith("s3://") and Path(out_parent).is_absolute()
                            and str(Path(out_parent).resolve()) == _default_location())):
            out_parent = None           # the displayed default location, submitted as typed: same as leaving it out
        try:
            job = s.queue.submit(aoi.geojson(), plan, name=plan["name"] or "area", config=pipeline_config(),
                                 model=model, profile=profile, options={"refine": refine, "keep_composites": bool(body["keep_composites"]) if "keep_composites" in body else keep_composites_default(), "urban_greenery": urban},
                                 output_parent=out_parent)
        except JobError as e:
            raise HTTPException(422, str(e))
        settings.write_last_output_parent(_settings_path(), _remembered(out_parent))
        return _job_view(job, s.queue)

    def _remembered(out_parent: str | None) -> str | None:
        if not out_parent:
            return None
        return out_parent if out_parent.startswith("s3://") else str(Path(out_parent).resolve())

    @app.get("/api/jobs")
    def jobs():
        s = svc.get()
        return {"jobs": [_job_view(j, s.queue) for j in s.store.list()]}

    def _job_or_404(job_id: str) -> dict:
        try:
            return svc.get().store.load(job_id)
        except JobError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str):
        return _job_view(_job_or_404(job_id), svc.get().queue)

    @app.get("/api/jobs/{job_id}/log")
    def job_log(job_id: str, offset: int = 0):
        _job_or_404(job_id)
        text, new = svc.get().store.read_log(job_id, max(offset, 0))
        return {"text": text, "offset": new}

    @app.post("/api/jobs/{job_id}/reveal")
    def job_reveal(job_id: str, request: Request):
        """Local results: open the stored folder in the OS file manager (this machine only; no client path is used).
        S3 results: nothing to open, so return the ``s3://`` URI for the client to show or copy."""
        out_ref = svc.get().store.results_dir(_job_or_404(job_id))
        out = out_ref.local_path()
        if out is None:
            return {"ok": True, "opened": False, "path": out_ref.uri, "uri": out_ref.uri}
        _local_only(request)
        if not out.is_dir():
            raise HTTPException(404, "folder not found")
        try:
            fsbrowse.open_in_file_manager(out)
        except fsbrowse.FsError as e:
            raise HTTPException(e.status, e.message)
        return {"ok": True, "opened": True, "path": str(out)}

    @app.post("/api/jobs/{job_id}/cancel")
    def job_cancel(job_id: str):
        s = svc.get()
        _job_or_404(job_id)
        try:
            return _job_view(s.queue.cancel(job_id), s.queue)
        except JobError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/jobs/{job_id}/resume")
    def job_resume(job_id: str):
        s = svc.get()
        _job_or_404(job_id)
        try:
            return _job_view(s.queue.resume(job_id), s.queue)
        except JobError as e:
            raise HTTPException(409, str(e))

    # ------------------------------------------------------------------ result viewer
    def _month_or_404(job: dict, ym: str) -> dict:
        if not re.fullmatch(r"\d{6}", ym):
            raise HTTPException(404, "months are written YYYYMM")
        for m in job.get("months", []):
            if f"{m['year']}{m['month']:02d}" == ym:
                return m
        raise HTTPException(404, f"month {ym} is not part of this job")

    @app.get("/api/jobs/{job_id}/viewer")
    def job_viewer(job_id: str):
        """Everything the viewer needs for a job: its finished months with bounds, and the legend."""
        s = svc.get()
        job = _job_or_404(job_id)
        folder = _results_path(job)
        model = job.get("model") or {}
        months, first_class = [], None
        for m in job.get("months", []):
            files = render.month_files(folder, m)
            if "class" not in files:
                continue
            first_class = first_class or files["class"]
            try:
                with files["class"].read() as local:
                    bounds = render.bounds_latlng(local)
            except Exception as e:      # an unreadable file hides that month rather than the whole viewer
                log.warning("viewer: %s: %s", files["class"].name, e)
                continue
            months.append({"year": m["year"], "month": m["month"], "key": f"{m['year']}{m['month']:02d}",
                           "status": m["status"], "attention": bool(m.get("attention")),
                           "reason": m.get("reason"), "stats": m.get("stats"), "has_class": True,
                           "bounds": bounds, "v": _version(files["class"], model),
                           "imagery_months": imagery.input_months((m["year"], m["month"]), model)})
        codes = render.refinement_codes(model) if (job.get("options") or {}).get("refine") else {}
        return {"id": job_id, "name": job["name"], "model": model.get("id"), "model_kind": model.get("kind"),
                "refined": bool(codes), "months": months,
                "pair": pairing.pick_pair([(m["year"], m["month"]) for m in months]),
                "legend": render.legend(model, first_class, codes)}

    @app.get("/api/jobs/{job_id}/render/{ym}/{kind}.png")
    def job_render(job_id: str, ym: str, kind: str, hide: str | None = None):
        """A month's class map as a Web-Mercator PNG. ``hide`` lists class codes to leave out."""
        s = svc.get()
        job = _job_or_404(job_id)
        month = _month_or_404(job, ym)
        try:
            hidden = render.parse_hidden(hide)
            files = render.month_files(_results_path(job), month)
            if kind not in render.KINDS or kind not in files:
                raise HTTPException(404, f"no {kind} output for {ym}")
            png = render.render_png(files[kind], kind, hidden, excluded=render.excluded_codes(job.get("model")))
        except render.RenderError as e:
            raise HTTPException(422, str(e))
        # the page adds ?v=<mtime>, so a rebuilt month gets a new URL and an old one can be cached for good
        return FileResponse(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    def _sentinel(cls: Ref, ym: tuple[int, int] | None, job: dict | None,
                  input_month: str | None, lat: float | None, lng: float | None):
        months = imagery.input_months(ym, (job or {}).get("model"))
        if not months:
            raise HTTPException(404, "The class map has no recorded prediction month.")
        anchor = months[-1]
        selected = input_month if input_month is not None else anchor
        if selected not in months:
            raise HTTPException(422, "Select a Sentinel input month for this prediction.")
        if (lat is None) != (lng is None):
            raise HTTPException(422, "Supply both lat and lng to inspect Sentinel imagery.")
        try:
            source, provenance = imagery.source(cls, selected, anchor, job)
            if lat is not None and lng is not None:
                with source.read() as local:
                    pixel = render.inspect(None, local, lat, lng, {}, int(selected[:4]), int(selected[4:]))
                return {"quality": pixel["quality"], "day": pixel["day"], "date": pixel["date"]}
            png = render.sentinel_png(source, cls)
        except (imagery.ImageryUnavailable, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e
        except (RasterioError, OSError, ValueError) as e:
            log.warning("Sentinel preview for %s (%s): %s", cls.name, selected, e)
            raise HTTPException(422, "Could not read or align Sentinel imagery for this month.") from e
        return FileResponse(png, media_type="image/png",
                            headers={"X-Sentinel-Source": provenance, "Cache-Control": "private, no-cache"})

    @app.get("/api/jobs/{job_id}/imagery/{ym}")
    def job_imagery(job_id: str, ym: str, input_month: str | None = None,
                    lat: float | None = None, lng: float | None = None):
        """The aligned Sentinel preview, or acquisition details when lat/lng are provided."""
        job = _job_or_404(job_id)
        month = _month_or_404(job, ym)
        files = render.month_files(_results_path(job), month)
        if "class" not in files:
            raise HTTPException(404, f"no class map for {ym}")
        return _sentinel(files["class"], (month["year"], month["month"]), job, input_month, lat, lng)

    # ------------------------------------------------------------------ per-map statistics
    def _polygon_or_404(poly: str) -> tuple[dict, Any]:
        """A registered statistics polygon: ``({id, name, area_m2}, WGS84 geometry)``, or 404 for an unknown id."""
        try:
            stored = polygons.load(poly)
        except LookupError as e:
            raise HTTPException(404, str(e), headers={POLYGON_PROBLEM: "unknown"})
        geom = shape(stored["geometry"])
        return {"id": poly, "name": stored["name"], "area_m2": geodesic_area_m2(geom)}, geom

    def _stats(path: Ref, poly: str | None = None, excluded: frozenset[int] = render.EXCLUDED_CODES) -> dict:
        info = None
        try:
            if poly is None:
                res = classmap.cached_count_classes(path)
            else:
                info, geom = _polygon_or_404(poly)
                res = classmap.cached_count_classes_in_polygon(path, geom, poly)
        except classmap.PolygonTooSmallError as e:
            raise HTTPException(422, str(e), headers={POLYGON_PROBLEM: "too-small"})
        except classmap.ClassMapError as e:      # one bad map is a 422 for that request only
            raise HTTPException(422, str(e))
        counts = {c: n for c, n in res["counts"].items() if int(c) not in excluded}
        out = {**res, "counts": counts, "total": int(sum(counts.values()))}    # percentages are of what is shown
        if info is not None:       # coverage follows what is shown, so it agrees with the classified area
            out |= {"coverage": out["total"] / res["polygon_pixels"], "polygon": info}
        return out

    @app.get("/api/jobs/{job_id}/stats/{ym}")
    def job_stats(job_id: str, ym: str, poly: str | None = None):
        """Pixels per class, nodata and classified total for one finished month of a job.

        With ``poly`` (a registered statistics polygon id) only pixels whose centre lies inside it are counted.
        """
        s = svc.get()
        job = _job_or_404(job_id)
        month = _month_or_404(job, ym)
        files = render.month_files(_results_path(job), month)
        if "class" not in files:
            raise HTTPException(404, f"no class map for {ym}")
        return _stats(files["class"], poly, render.excluded_codes(job.get("model")))

    @app.get("/api/raster/stats")
    def raster_stats(path: str, poly: str | None = None):
        """Pixels per class, nodata and classified total for one class map in the data or runs folders."""
        src = _picker_call(_allowed, path)
        cls, _ = _picker_call(picker.class_and_image, src)
        model, _ = _folder_model(cls)
        return _stats(cls, poly, render.excluded_codes(model))

    # ------------------------------------------------------------------ pixel inspector and file picker
    def _names(legend_rows: list[dict]) -> dict[int, str]:
        return {r["code"]: r["name"] for r in legend_rows}

    def _output_roots() -> list[str]:
        """The results folder recorded in every job (a path or s3:// prefix): extra roots the picker may open from."""
        return [j["output_dir"] for j in svc.get().store.list() if j.get("output_dir")]

    def _job_label(src: Ref) -> str:
        """The folder a class map sits in, relative to the data or runs folder it was found under."""
        return picker.job_label(src, _output_roots())

    def _allowed(path: str) -> Ref:
        return picker.resolve_allowed(path, _output_roots())

    def _picker_call(fn, *a):
        try:
            return fn(*a)
        except picker.PickerError as e:
            raise HTTPException(e.status, e.message)

    def _pixel(lat: float, lng: float, cls, img, names, year=None, month=None,
               excluded=render.EXCLUDED_CODES):
        try:
            refs = [r for r in (cls, img) if r is not None]
            with read_all(refs) as paths:
                got = iter(paths)
                lcls = next(got) if cls is not None else None
                limg = next(got) if img is not None else None
                return render.inspect(lcls, limg, lat, lng, names, year, month, excluded=excluded)
        except render.RenderError as e:
            raise HTTPException(422, str(e))
        except Exception as e:      # an unreadable raster is a 422 for the click, not a 500
            log.warning("inspect failed: %s", e)
            raise HTTPException(422, "could not read that pixel")

    @app.get("/api/jobs/{job_id}/inspect/{ym}")
    def job_inspect(job_id: str, ym: str, lat: float, lng: float):
        """Class, quality and acquisition date of the pixel at (lat, lng) in one month of a job."""
        s = svc.get()
        job = _job_or_404(job_id)
        month = _month_or_404(job, ym)
        files = render.month_files(_results_path(job), month)
        if not files:
            raise HTTPException(404, f"no output for {ym}")
        model = job.get("model") or {}
        codes = render.refinement_codes(model) if (job.get("options") or {}).get("refine") else {}
        names = _names(render.legend(model, files.get("class"), codes))
        return _pixel(lat, lng, files.get("class"), files.get("image"), names, month["year"], month["month"],
                      excluded=render.excluded_codes(model))

    def _folder_job(cls: Ref) -> dict | None:
        try:
            job = cls.sibling("job.json").read_json()
        except (OSError, ValueError):
            return _job_owning(cls)        # a results folder holds no job.json: ask the store
        return job if isinstance(job, dict) else None

    def _folder_model(cls: Ref) -> tuple[dict | None, dict]:
        """The model (and refinement codes) of the job folder a class map sits in, if its job.json says."""
        job = _folder_job(cls) or {}
        model = job.get("model")
        codes = render.refinement_codes(model) if model and (job.get("options") or {}).get("refine") else {}
        return model, codes

    def _job_owning(cls: Ref) -> dict | None:
        """The job whose results folder contains this class map, if any."""
        lp = cls.local_path()
        if lp is not None:
            try:
                lp = lp.resolve()
            except OSError:
                return None
        for j in svc.get().store.list():
            out = j.get("output_dir")
            if not out:
                continue
            if lp is None:
                if out.startswith("s3://") and cls.uri.startswith(out.rstrip("/") + "/"):
                    return j
                continue
            if out.startswith("s3://"):
                continue
            try:
                if lp.is_relative_to(Path(out).resolve()):
                    return j
            except OSError:
                continue
        return None

    def _folder_legend(cls: Ref | None) -> list[dict]:
        """Legend for a loose class map: the class list of the job it came from, else generic names."""
        if cls is None:
            return []
        model, codes = _folder_model(cls)
        if not (model or {}).get("classes"):
            with cls.read() as local:
                model = {"classes": {str(c): f"class {c}" for c in sorted(render.present_codes(local))}}
        return render.legend(model, cls, codes)

    @app.get("/api/class-maps")
    def class_maps():
        """Class maps under the data and runs folders and job results folders, grouped by area name across every job folder."""
        return picker.list_class_maps(_output_roots())

    @app.get("/api/raster/viewer")
    def raster_viewer(path: list[str] = Query(default=[])):
        """The same payload as a job's viewer, for one or more class maps of one area, oldest month first."""
        if not path:
            raise HTTPException(422, "missing file path")
        if len(path) > MAX_MAPS:
            raise HTTPException(422, f"at most {MAX_MAPS} class maps can be loaded together")
        entries = []
        for raw in dict.fromkeys(path):
            src = _picker_call(_allowed, raw)
            cls, _ = _picker_call(picker.class_and_image, src)
            entries.append((src, cls, picker.year_month(src)))
        if len(entries) > 1:
            if len({picker.area_name(s) for s, _, _ in entries}) > 1:
                raise HTTPException(422, "class maps of different areas cannot be loaded together")
            if any(ym is None for _, _, ym in entries):
                raise HTTPException(422, "every class map needs a year and month in its file name to be loaded with others")
        entries.sort(key=lambda e: (e[2] or (0, 0), str(e[0])))
        counts: dict = {}
        for _, _, ym in entries:
            counts[ym] = counts.get(ym, 0) + 1
        months, legend_rows = [], {}
        for i, (src, cls, ym) in enumerate(entries):
            try:
                with cls.read() as local:
                    bounds = render.bounds_latlng(local)
            except Exception as e:
                raise HTTPException(422, f"{src.name}: {e}")
            job = _job_label(src)
            label = f"{render.MONTH_ABBR[ym[1] - 1]} {ym[0]}" if ym else picker._stem(src)
            if ym and counts[ym] > 1:
                label += f" · {job}"
            model, _ = _folder_model(cls)
            months.append({"year": ym[0] if ym else None, "month": ym[1] if ym else None,
                           "key": f"m{i}" if len(entries) > 1 else "file", "label": label, "path": _ref_str(src),
                           "job": job, "status": "done", "attention": False, "reason": None, "stats": None,
                           "has_class": True, "bounds": bounds, "v": _version(cls, model),
                           "imagery_months": imagery.input_months(ym, model)})
            for row in _folder_legend(cls):
                legend_rows.setdefault(row["code"], row)
        legend = [legend_rows[c] for c in sorted(legend_rows)]
        first = entries[0][0]
        return {"id": None, "path": _ref_str(first), "name": picker.area_name(first), "model": None,
                "refined": any(r["refined"] for r in legend), "multi": len(entries) > 1,
                "months": months, "legend": legend,
                "pair": pairing.pick_pair([(m["year"], m["month"]) if m["year"] else None for m in months])}

    @app.get("/api/raster/render/{kind}.png")
    def raster_render(kind: str, path: str, hide: str | None = None):
        src = _picker_call(_allowed, path)
        cls, _ = _picker_call(picker.class_and_image, src)
        if kind not in render.KINDS:
            raise HTTPException(404, f"no {kind} for {src.name}")
        try:
            model, _ = _folder_model(cls)
            png = render.render_png(cls, kind, render.parse_hidden(hide), excluded=render.excluded_codes(model))
        except render.RenderError as e:
            raise HTTPException(422, str(e))
        return FileResponse(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/raster/imagery")
    def raster_imagery(path: str, input_month: str | None = None,
                       lat: float | None = None, lng: float | None = None):
        src = _picker_call(_allowed, path)
        cls, _ = _picker_call(picker.class_and_image, src)
        return _sentinel(cls, picker.year_month(src), _folder_job(cls), input_month, lat, lng)

    # ------------------------------------------------------------------ comparison of two maps
    def _compare_side(ref: str) -> dict:
        """One side of a comparison: ``job:<id>/<YYYYMM>`` or a class-map path in the data or runs folders."""
        if ref.startswith("job:"):
            job_id, _, ym = ref[4:].partition("/")
            s = svc.get()
            job = _job_or_404(job_id)
            month = _month_or_404(job, ym)
            files = render.month_files(_results_path(job), month)
            if "class" not in files:
                raise HTTPException(404, f"no class map for {ym}")
            model = job.get("model") or {}
            codes = render.refinement_codes(model) if (job.get("options") or {}).get("refine") else {}
            return {"path": files["class"], "model": model.get("id"), "legend": render.legend(model, files["class"], codes),
                    "excluded": render.excluded_codes(model),
                    "label": f"{render.MONTH_ABBR[month['month'] - 1]} {month['year']}", "job": job["name"],
                    "area": job["name"], "ym": (month["year"], month["month"]), "file": files["class"].name}
        src = _picker_call(_allowed, ref)
        cls, _ = _picker_call(picker.class_and_image, src)
        model, _ = _folder_model(cls)
        ym = picker.year_month(src)
        return {"path": cls, "model": (model or {}).get("id"), "legend": _folder_legend(cls),
                "excluded": render.excluded_codes(model),
                "label": f"{render.MONTH_ABBR[ym[1] - 1]} {ym[0]}" if ym else picker._stem(src), "job": _job_label(src),
                "area": picker.area_name(src), "ym": ym, "file": cls.name}

    def _without_excluded(tr: dict, excluded: frozenset[int]) -> dict:
        """Drop the excluded classes' rows and columns from a transition matrix; their pixels count as left out."""
        keep = [i for i, c in enumerate(tr["codes"]) if c not in excluded]
        matrix = [[tr["matrix"][i][j] for j in keep] for i in keep]
        total = sum(map(sum, matrix))
        return {**tr, "codes": [tr["codes"][i] for i in keep], "matrix": matrix,
                "excluded": tr["excluded"] + tr["total"] - total, "total": total}

    def _compare(a: str, b: str, poly: str | None = None) -> tuple[dict, list[dict]]:
        """The compare result for two refs (``a`` is From), and the two resolved sides.

        With ``poly`` every table counts only pixels inside that registered polygon, each side reports its
        coverage and a gap between the two coverages adds a warning.
        """
        info = geom = None
        if poly is not None:
            info, geom = _polygon_or_404(poly)
        try:
            sides = [_compare_side(a), _compare_side(b)]
        except HTTPException:
            raise
        except Exception as e:      # an unreadable map (colour table) is a 422 for this comparison only
            log.warning("compare: %s", e)
            raise HTTPException(422, "could not read one of the class maps")
        excluded = sides[0]["excluded"] | sides[1]["excluded"]
        if sides[0]["excluded"] != sides[1]["excluded"]:
            for side in sides:
                side["legend"] = [row for row in side["legend"] if row["code"] not in excluded]
        stats = [_stats(x["path"], poly, excluded) for x in sides]
        try:
            with read_all([sides[0]["path"], sides[1]["path"]]) as (pa, pb):
                tr = classmap.transition_matrix(pa, pb, mask=geom)
        except classmap.PolygonTooSmallError as e:
            raise HTTPException(422, str(e), headers={POLYGON_PROBLEM: "too-small"})
        except classmap.ClassMapError as e:
            raise HTTPException(422, str(e))
        if tr["available"]:
            tr = _without_excluded(tr, excluded)
            tr["top"] = classmap.top_changes(tr["codes"], tr["matrix"])
        side = lambda i: {k: sides[i][k] for k in ("label", "job", "model", "file")} | stats[i]    # noqa: E731
        warns = compare.warnings(sides[0]["model"], sides[1]["model"], sides[0]["legend"], sides[1]["legend"])
        if sides[0]["excluded"] != sides[1]["excluded"]:
            warns.append("Classes hidden in either model are excluded from both sides of this comparison.")
        if info is not None:
            warns += compare.coverage_warnings(stats[0], stats[1], sides[0]["label"], sides[1]["label"])
        result = {"transitions": tr, "from": side(0), "to": side(1),
                  "classes": compare.class_table(stats[0], stats[1], sides[0]["legend"], sides[1]["legend"]),
                  "warnings": warns}
        if info is not None:
            result["polygon"] = info
        return result, sides

    @app.get("/api/compare")
    def compare_maps(a: str, b: str, poly: str | None = None):
        """Per-class comparison of two class maps (``a`` is From, ``b`` is To), with warnings.

        With ``poly`` (a registered statistics polygon id) only pixels whose centre lies inside it are compared.
        """
        return _compare(a, b, poly)[0]

    # ------------------------------------------------------------------ exports
    def ym(side: dict) -> str:
        """The month of a resolved side as ``YYYYMM`` for file names, or its label when it has no month."""
        return f"{side['ym'][0]}{side['ym'][1]:02d}" if side["ym"] else side["label"]

    @app.get("/api/export/excel")
    def export_excel(a: str, b: str, m: list[str] = Query(default=[]), how: str = "rule", note: str = "",
                     poly: str | None = None):
        """Workbook for the From/To pair ``a``/``b`` plus the time series of every loaded map ``m``.

        Built from the same results the compare panel shows. ``how`` is ``rule`` or ``hand``. With ``poly`` (a registered
        statistics polygon id) every number is clipped to it and the workbook says so: name, area, coverage, geometry, hectares.
        """
        if how not in export.HOW:
            raise HTTPException(422, "how must be 'rule' or 'hand'")
        if len(m) > MAX_MAPS:
            raise HTTPException(422, f"at most {MAX_MAPS} class maps can be exported together")
        result, sides = _compare(a, b, poly)
        refs = list(dict.fromkeys([a, b, *m]))
        loaded = []
        for ref in refs:
            side = sides[0] if ref == a else sides[1] if ref == b else _compare_side(ref)
            if side["area"] != sides[0]["area"]:
                raise HTTPException(422, "class maps of different areas cannot be exported together")
            st = _stats(side["path"], poly, side["excluded"] | sides[0]["excluded"] | sides[1]["excluded"])
            names = {r["code"]: r["name"] for r in side["legend"]}
            loaded.append({"label": side["label"], "job": side["job"], "total": st["total"], "nodata": st["nodata"],
                           "ym": side["ym"] or (9999, 99),
                           **({"coverage": st["coverage"], "pixel_area_m2": st["pixel_area_m2"]} if poly else {}),
                           "classes": [{"code": c, "name": names.get(c, f"class {c}"), "pixels": n,
                                        "pct": n / st["total"] * 100 if st["total"] else 0.0}
                                       for c, n in sorted((int(k), v) for k, v in st["counts"].items())]})
        loaded.sort(key=lambda x: (x["ym"], x["job"]))
        info = {"area": sides[0]["area"], "how": how, "note": note[:500], "loaded": loaded}
        if poly:
            info["polygon"] = _export_polygon(result)
        data = export.build_workbook(info, loaded, result)
        name = export.file_name(sides[0]["area"], ym(sides[0]), ym(sides[1]), info.get("polygon", {}).get("name"))
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{name}"',
                                 "Access-Control-Expose-Headers": "Content-Disposition"})

    def _export_polygon(result: dict) -> dict:
        """The polygon of a clipped compare result as the export builders want it: ``{name, area_m2, geojson}``."""
        poly = result["polygon"]
        return {"name": poly["name"], "area_m2": poly["area_m2"], "geojson": polygons.load(poly["id"])["geometry"]}

    def _chart_info(sides: list[dict], result: dict) -> dict:
        info = {"area": sides[0]["area"]}
        if "polygon" in result:
            info["polygon"] = {"name": result["polygon"]["name"]}
        return info

    def _chart_response(data: bytes, kind: str, sides: list[dict], result: dict) -> Response:
        name = export.chart_file_name(kind, sides[0]["area"], ym(sides[0]), ym(sides[1]),
                                      result.get("polygon", {}).get("name"))
        return Response(data, media_type="image/png",
                        headers={"Content-Disposition": f'attachment; filename="{name}"',
                                 "Access-Control-Expose-Headers": "Content-Disposition"})

    @app.get("/api/export/bar")
    def export_bar(a: str, b: str, poly: str | None = None):
        """Grouped bar chart PNG (From vs To percent per class, class colours) for the pair ``a``/``b``.

        With ``poly`` the bars count only pixels inside that registered polygon and the title says so.
        """
        result, sides = _compare(a, b, poly)
        return _chart_response(export.build_bar_chart(_chart_info(sides, result), result), "bars", sides, result)

    @app.get("/api/export/flow")
    def export_flow(a: str, b: str, poly: str | None = None):
        """Flow chart PNG of the transitions for the pair ``a``/``b``; 422 with the reason when the grids differ.

        With ``poly`` only pixels inside that registered polygon are in the ribbons and the title says so.
        """
        result, sides = _compare(a, b, poly)
        try:
            data = export.build_flow_chart(_chart_info(sides, result), result)
        except ValueError as e:
            raise HTTPException(422, f"No flow chart: {e}")
        return _chart_response(data, "flow", sides, result)

    @app.get("/api/raster/inspect")
    def raster_inspect(path: str, lat: float, lng: float):
        src = _picker_call(_allowed, path)
        cls, img = _picker_call(picker.class_and_image, src)
        names = _names(_folder_legend(cls))
        ym = picker.year_month(src)
        model, _ = _folder_model(cls)
        return _pixel(lat, lng, cls, img, names, *(ym or (None, None)), excluded=render.excluded_codes(model))

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    class _RevalidatedStatic(StaticFiles):
        """Static assets are revalidated on every load, so an edited app.js is never served stale from the browser cache."""
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    app.mount("/static", _RevalidatedStatic(directory=STATIC_DIR), name="static")
    return app


app = create_app()
