"""Sequential job runner of the v3 UI: plan a map, build the missing composites (and SCL sidecars), apply the
seasonal lag fallback, predict the class map. A map that already exists is reused without any work."""
from __future__ import annotations

import logging
import threading
import uuid
from typing import Callable

from landcover_v3 import plan as planner
from landcover_v3.composite_io import composite_done
from landcover_v3.paths import composite_path

log = logging.getLogger("landcover_v3_ui.jobs")


def default_build(cfg) -> Callable[[list[tuple[str, int, int]]], None]:
    """Build tile-months from CDSE (credentials from env / .env); imported lazily so the UI starts without them."""
    def build(items):
        from landcover_v3.composite_run import run_composites
        from landcover_v3.credentials import load_credentials
        from landcover_v3.s3fetch import S3Fetcher
        from landcover_v3.search import get_scene_table

        years = sorted({y for _, y, _ in items})
        run_composites(items, lambda t: [s for y in years for s in get_scene_table(t, y)],
                       S3Fetcher(load_credentials(None)), cfg)
    return build


def default_predict(run, tile, y, m, mode):
    from landcover_v3.predict import predict_tile_month
    return predict_tile_month(run, tile, y, m, mode)


class JobRunner:
    def __init__(self, build=None, predict=None, threaded: bool = True):
        self._build, self._predict, self.threaded = build, predict, threaded
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._queue_lock = threading.Lock()      # jobs run one at a time

    def submit(self, cfg, p: dict) -> dict:
        job = {"id": uuid.uuid4().hex[:12], "status": "queued", "plan": p, "tile": p["tile"], "month": p["month"],
               "mode": p["mode"], "run": p["run"], "map_key": p["map_key"], "reused": p["reuse"], "error": None,
               "log": []}
        with self._lock:
            self.jobs[job["id"]] = job
        if self.threaded:
            threading.Thread(target=self._run, args=(cfg, job), daemon=True).start()
        else:
            self._run(cfg, job)
        return job

    def get(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)

    def _build_items(self, cfg, items: list[tuple[str, int, int]]) -> None:
        (self._build or default_build(cfg))(items)

    def _run(self, cfg, job: dict) -> None:
        with self._queue_lock:
            try:
                job["status"] = "running"
                self._execute(cfg, job)
                job["status"] = "done"
            except Exception as e:
                log.exception("job %s failed", job["id"])
                job["status"], job["error"] = "failed", str(e)

    def _execute(self, cfg, job: dict) -> None:
        # the plan is recomputed here so a map or composite created since planning is reused
        p = planner.plan_job(job["tile"], *map(int, job["month"].split("-")), job["mode"], job["run"])
        job["plan"] = p
        if p["reuse"]:
            job["reused"] = True
            job["log"].append(f"class map {p['map_key']} exists: reused")
            return
        job["reused"] = False
        tile = job["tile"]
        if p["build"]:
            job["log"].append("building " + ", ".join(planner.fmt(c) for c in p["build"]))
            self._build_items(cfg, [(tile, y, m) for y, m in p["build"]])
        for c in p["composites"]:                   # a lag without scenes: try M-k-1, then M-k+1
            if c["role"].startswith("lag") and not composite_path(tile, *c["month"]).exists() and c["fallbacks"]:
                for fb in c["fallbacks"]:
                    y, m = map(int, fb.split("-"))
                    if composite_path(tile, y, m).exists():
                        break
                    self._build_items(cfg, [(tile, y, m)])
                    if composite_path(tile, y, m).exists():
                        job["log"].append(f"{c['role']} {c['wanted']} has no scenes: using {fb}")
                        break
        anchor = next(c for c in p["composites"] if c["role"] == "anchor")["month"]
        if not composite_path(tile, *anchor).exists():
            raise RuntimeError(f"no composite for {tile} {planner.fmt(anchor)} (no scenes or the build failed)")
        job["log"].append("predicting")
        (self._predict or default_predict)(job["run"], tile, anchor[0], anchor[1], job["mode"])
