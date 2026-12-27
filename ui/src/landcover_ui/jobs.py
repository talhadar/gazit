"""Persistent job store and sequential job runner.

A job lives in its own folder under the jobs root::

    <root>/<job id>/aoi.geojson   the exact polygon the job was started with
                    job.json      dates, month plan, tiles, projection, model, options, per-month status
                    job.log       runner messages plus the streamed output of every step

``<root>`` is the ``jobs`` storage kind (local or S3). Results go to a separate *results location* (a local
folder or an S3 prefix, default: the job's own folder); ``output_dir`` in the record is that location as a
path (local) or ``s3://`` URI. On S3 the log is appended to a local scratch file and uploaded periodically and
at job end.

Per month the runner first looks the month up in the class map store (same polygon, pipeline version and the
job's pinned model): a hit is copied into the results folder and the month is done (``reused: true``) without any
download or classification. Otherwise it runs, as subprocesses of the ``landcover`` CLI: ``composite`` for every
tile whose composite is not cached, then ``mosaic --classify`` (buffered mosaic, predict classes only, mask and
crop). A seasonal model (``model.lag_offsets``) also needs, per month M, the composites M-k: each is reused when
cached, otherwise built, falling back to M-k-1 then M-k+1 when a month has no scenes (the month fails with the reason
when none works). The lag months used go to ``mosaic --lag-months`` and are recorded in the month's ``lags``.
Cleanup then keeps any composite a month that is still to run may need (as its anchor, a lag or a lag fallback).
Steps run as subprocesses, so the runner works the same on Windows and in tests with fake steps.

Month status: waiting, downloading (composites being built), ready (composites built, waiting for the classifier),
classifying (mosaic + predict), done, partial (some tile had no scenes), failed, skipped.
A legacy ``running`` value may still be read from old job records.
Job status: queued, running, done, failed (some month failed), cancelled, interrupted.
"""
from __future__ import annotations

import json
import inspect
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from landcover import classify_month, classmap_store, urban_greenery  # imported here, never first inside a worker thread:
from landcover.aoi import load_aoi                                    # a late import there breaks later fork() calls on macOS
from landcover.lags import lag_candidates
from landcover.predict import window_months
from landcover.storage import STORAGE_ENV, Ref

log = logging.getLogger("landcover_ui.jobs")

ATTENTION_BAD_PCT = 20.0           # same threshold as the pipeline's composite report
FINAL_MONTH = ("done", "partial")  # months resume leaves alone
IN_FLIGHT_MONTH = ("downloading", "ready", "classifying", "running")  # reset to waiting on restart

# executor(argv, log_path, cancel_event, prefix=None) -> exit code. Appends the step's output to ``log_path``,
# each streamed line starting with ``prefix`` when given. Executors that don't take a prefix still work.
Executor = Callable[..., int]


LOG_SYNC_SECONDS = 5.0     # how often a running job's log is uploaded when jobs live on S3


def default_jobs_root() -> Ref:
    from landcover.paths import jobs_dir
    return jobs_dir()


def child_env() -> dict:
    """Environment for pipeline subprocesses: ours, plus the active storage config (absolute path), so a
    job writes where the UI reads. Artifact-bucket credentials ride along in the inherited environment."""
    from landcover.paths import storage
    storage()                                   # loads .env into os.environ when the config came from there
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    cfg = env.get(STORAGE_ENV)
    if cfg:
        env[STORAGE_ENV] = str(Path(cfg).expanduser().resolve())
    return env


def location_arg(ref: Ref) -> str:
    """A ref as a CLI argument: the plain path when local, else its URI."""
    p = ref.local_path()
    return str(p) if p is not None else ref.uri


def _results_ref(raw: str) -> Ref:
    from landcover.paths import location
    return location(raw)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a step and the workers it spawned (the predictor runs a process pool)."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        proc.kill()


def subprocess_executor(argv: list, log_path: Path, cancel: threading.Event, prefix: str | None = None) -> int:
    """Run ``argv``, streaming stdout+stderr into the log (each line after ``prefix``); kill the process tree on cancel."""
    pre = f"{prefix} ".encode() if prefix else b""
    env = child_env()
    kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
              else {"start_new_session": True})
    with open(log_path, "ab", buffering=0) as fh:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **kwargs)

        def pump():
            for line in proc.stdout:
                fh.write(pre + line)

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        while proc.poll() is None:
            if cancel.wait(0.2):
                _kill_tree(proc)
                break
        proc.wait()
        t.join(timeout=5)
        return proc.returncode


class JobError(RuntimeError):
    pass


def _is_s3(raw: str) -> bool:
    return raw.startswith("s3://")


def _probe(folder: Ref) -> None:
    """Write and delete a small object under ``folder``; raises on any failure."""
    probe = folder / f".write-test-{os.getpid()}-{threading.get_ident()}"
    with probe.write() as p:
        p.write_bytes(b"")
    probe.delete()


def _problem_text(e: Exception) -> str:
    return getattr(e, "strerror", None) or str(e) or type(e).__name__


def validate_output_parent(raw: str) -> Ref:
    """The chosen results parent (a local folder or an ``s3://`` prefix), proven writable by a probe write+delete.

    A local folder is created when only its parent exists. Raises ``JobError`` with a message for the user on
    any problem. Nothing is left behind on failure.
    """
    raw = (raw or "").strip()
    if not raw:
        raise JobError("results folder is empty")
    if _is_s3(raw):
        try:
            ref = _results_ref(raw)
        except (ValueError, NotImplementedError) as e:
            raise JobError(f"invalid results location {raw}: {e}")
        try:
            _probe(ref)
        except Exception as e:
            raise JobError(f"cannot write to the results location {raw}: {_problem_text(e)}")
        return ref
    p = Path(raw)
    if not p.is_absolute():
        raise JobError(f"results folder must be an absolute path: {raw}")
    p = p.resolve()
    created = False
    if not p.exists():
        if not p.parent.is_dir():
            raise JobError(f"the parent folder does not exist: {p.parent}")
        try:
            p.mkdir()
            created = True
        except OSError as e:
            raise JobError(f"cannot create the results folder {p}: {e.strerror or e}")
    elif not p.is_dir():
        raise JobError(f"results folder is not a folder: {p}")
    ref = _results_ref(str(p))
    try:
        _probe(ref)
    except OSError as e:
        if created:
            try:
                p.rmdir()
            except OSError:
                pass
        raise JobError(f"cannot write to the results folder {p}: {e.strerror or e}")
    return ref


def results_dir_problem(folder: Ref) -> str | None:
    """Why ``folder`` can't take results right now (missing, not a folder, not writable), or None if it can."""
    lp = folder.local_path()
    try:
        if lp is not None and not lp.is_dir():
            return "folder not found"
        _probe(folder)
    except Exception as e:
        return _problem_text(e)
    return None


def _taken(ref: Ref) -> bool:
    """Whether anything already lives at ``ref`` (a folder, or any object under the prefix)."""
    lp = ref.local_path()
    return lp.exists() if lp is not None else bool(ref.list().objects)


class JobStore:
    """Reads and writes job folders under the ``jobs`` kind. All writes of job.json are atomic and serialised."""

    def __init__(self, root: "Ref | Path | str | None" = None):
        if root is None:
            self.root = default_jobs_root()
        elif isinstance(root, Ref):
            self.root = root
        else:
            self.root = _results_ref(str(Path(root).resolve()))
        self._lock = threading.RLock()
        lp = self.root.local_path()
        if lp is not None:
            lp.mkdir(parents=True, exist_ok=True)

    @property
    def local_root(self) -> Path | None:
        """The jobs folder on disk, or None when jobs live on S3."""
        return self.root.local_path()

    def folder(self, job_id: str) -> Ref:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", job_id) or job_id.startswith("."):
            raise JobError(f"invalid job id {job_id!r}")
        return self.root / job_id

    def results_dir(self, job: dict) -> Ref:
        """Where a job's per-month outputs live: its ``output_dir``, or its own folder for older jobs."""
        out = job.get("output_dir")
        return _results_ref(out) if out else self.folder(job["id"])

    @staticmethod
    def location_str(ref: Ref) -> str:
        """How a results location is recorded: an absolute path when local, else its ``s3://`` URI."""
        p = ref.local_path()
        return str(p.resolve()) if p is not None else ref.uri

    def create(self, aoi: dict, plan: dict, *, name: str, config: Path, model: dict | None = None,
               profile: str | None = None, options: dict | None = None,
               output_parent: "str | Path | None" = None) -> dict:
        """New queued job. ``aoi`` is the normalised GeoJSON, ``plan`` the plan dict (tiles, months, ...).

        ``output_parent`` is the location chosen for the results (a local folder or ``s3://`` prefix); they go to
        ``<output_parent>/<job id>``. Without it the results stay in the job's own folder.
        """
        with self._lock:
            parent = validate_output_parent(str(output_parent)) if output_parent else None
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            job_id, n = f"{name}_{stamp}", 1
            while _taken(self.folder(job_id)) or (parent is not None and _taken(parent / job_id)):
                n += 1
                job_id = f"{name}_{stamp}-{n}"
            folder = self.folder(job_id)
            out = parent / job_id if parent is not None else folder
            lp = out.local_path()
            if lp is not None:
                try:
                    lp.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    raise JobError(f"cannot create the results folder {lp}: {e.strerror or e}")
            aoi_text = json.dumps(aoi)
            try:
                (folder / "aoi.geojson").write_text(aoi_text)
                if out != folder:
                    (out / "aoi.geojson").write_text(aoi_text)
            except OSError as e:
                raise JobError(f"cannot write to the results location {out.uri}: {_problem_text(e)}")
            months = [{"year": m["year"], "month": m["month"],
                       "status": "skipped" if m.get("future") else "waiting",
                       "reason": "month is in the future" if m.get("future") else None,
                       "future": bool(m.get("future")), "attention": False,
                       "tiles": {}, "stats": None, "outputs": {}} for m in plan["months"]]
            job = {"id": job_id, "name": name, "status": "queued", "created": _now(), "started": None,
                   "finished": None, "output_dir": self.location_str(out), "config": str(config), "profile": profile,
                   "model": model, "options": options or {},
                   "date_from": plan.get("date_from"), "date_to": plan.get("date_to"),
                   "months_mode": plan.get("months_mode") or "range",
                   "projection": plan["projection"],
                   "tiles": [t["tile"] for t in plan["tiles"]["selected"]],
                   "plan": plan, "months": months, "summary": None}
            if plan.get("every_months") is not None:     # cadence jobs; older records have only months_mode
                job.update(every_months=plan["every_months"], start=plan.get("start"), end=plan.get("end"))
            self.save(job)
            self.log_path(job_id).touch()
            self.sync_log(job_id)
            return job

    def save(self, job: dict) -> None:
        with self._lock:
            ref = self.folder(job["id"]) / "job.json"
            # On Windows os.replace raises "Access is denied" while another handle (the UI polling
            # job.json, antivirus, the indexer) has the target open: retry briefly.
            for attempt in range(40):
                try:
                    ref.write_json(job, indent=1)
                    return
                except PermissionError:
                    if attempt == 39:
                        raise
                    time.sleep(0.05)

    def load(self, job_id: str) -> dict:
        ref = self.folder(job_id) / "job.json"
        with self._lock:
            try:
                job = ref.read_json()
            except FileNotFoundError:
                raise JobError(f"no such job {job_id!r}")
        job.setdefault("months_mode", "range")      # jobs from before the mode existed
        return job

    def list(self) -> list[dict]:
        """All jobs under the jobs location, newest first, without the bulky plan."""
        out = []
        for pre in self.root.list(delimiter=True).prefixes:
            try:
                j = (pre / "job.json").read_json()
            except (OSError, ValueError):
                continue
            if not isinstance(j, dict) or "created" not in j or "id" not in j:
                continue
            j.pop("plan", None)
            j.setdefault("months_mode", "range")
            out.append(j)
        return sorted(out, key=lambda j: (j["created"], j["id"]), reverse=True)

    # -- log: appended locally, uploaded when the jobs location is remote ------------------------------
    def log_path(self, job_id: str) -> Path:
        """The local file the log is appended to: the real ``job.log`` on local storage, else a scratch copy."""
        ref = self.folder(job_id) / "job.log"
        lp = ref.local_path()
        if lp is not None:
            lp.parent.mkdir(parents=True, exist_ok=True)
            return lp
        from landcover.paths import storage
        with self._lock:
            d = storage().resolved_cache_root / "job-logs" / job_id
            d.mkdir(parents=True, exist_ok=True)
            f = d / "job.log"
            if not f.exists():                        # resumed on this machine: continue the uploaded log
                try:
                    f.write_text(ref.read_text(), encoding="utf-8")
                except OSError:
                    pass
        return f

    def _remote_log(self, job_id: str) -> bool:
        return (self.folder(job_id) / "job.log").local_path() is None

    def sync_log(self, job_id: str) -> None:
        """Upload the local log copy when jobs live on S3 (no-op locally). Never raises: a missed upload is retried."""
        if not self._remote_log(job_id):
            return
        src = self.log_path(job_id)
        try:
            if src.exists():
                with (self.folder(job_id) / "job.log").write() as p:
                    p.write_bytes(src.read_bytes())
        except Exception as e:
            log.warning("could not upload the log of %s: %s", job_id, e)

    def read_log(self, job_id: str, offset: int = 0) -> tuple[str, int]:
        """(text from byte ``offset``, new offset) so a client can poll for the tail."""
        p = self.log_path(job_id)
        if not p.exists():
            if not self._remote_log(job_id):
                return "", 0
            try:                                     # another machine's job: read the uploaded copy
                data = (self.folder(job_id) / "job.log").read_text().encode()
            except OSError:
                return "", 0
            return data[offset:].decode("utf-8", "replace"), len(data)
        with open(p, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
        return data.decode("utf-8", "replace"), offset + len(data)

    def append_log(self, job_id: str, msg: str) -> None:
        with self._lock, open(self.log_path(job_id), "a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    def mark_interrupted(self) -> list[str]:
        """Server restart: jobs that were running cannot be. Returns the ids changed."""
        changed = []
        with self._lock:
            for j in self.list():
                if j["status"] != "running":
                    continue
                job = self.load(j["id"])
                job["status"] = "interrupted"
                for m in job["months"]:
                    if m["status"] in IN_FLIGHT_MONTH:
                        m["status"] = "waiting"
                        m["reason"] = "interrupted"
                self.save(job)
                self.append_log(job["id"], "server restarted: job marked interrupted")
                self.sync_log(job["id"])
                changed.append(job["id"])
        return changed


def _default_composite_exists(tile: str, year: int, month: int) -> bool:
    from landcover.paths import composite_path
    return composite_path(tile, year, month).exists()


def _default_composite_delete(tiles: list[str], year: int, month: int) -> list[tuple[Ref, int, str]]:
    from landcover.composite_io import free_month_composites
    return free_month_composites(tiles, year, month)


class JobRunner:
    """Runs jobs month by month. Calling ``run_job`` on an unfinished job resumes it."""

    def __init__(self, store: JobStore, executor: Executor = subprocess_executor,
                 composite_exists: Callable[[str, int, int], bool] | None = None,
                 python: str | None = None,
                 composite_delete: Callable[[list, int, int], list] | None = None):
        self.store = store
        self.executor = executor
        self.python = python or sys.executable
        self._composite_exists = composite_exists or _default_composite_exists
        self._composite_delete = composite_delete or _default_composite_delete
        self.cancel_event = threading.Event()
        self._lock = threading.RLock()   # guards every change and save of the job record
        self._unfinished: set[tuple[int, int]] = set()   # months of the running job that have no outcome yet
        self._freed: set[tuple[int, int]] = set()        # composite months already cleaned up in this run
        self._built: set[tuple[int, int]] = set()        # lag composite months this run built (its own to clean up)
        self._built_tiles: set[tuple[str, int, int]] = set()

    def _save(self, job: dict) -> None:
        with self._lock:
            self.store.save(job)

    def _set(self, job: dict, m: dict, status: str, reason: str | None = None, *, save: bool = True) -> None:
        """Change a month's status and reason under the lock, and save the job record."""
        with self._lock:
            m["status"], m["reason"] = status, reason
            if save:
                self.store.save(job)

    def _call_executor(self, argv: list, log_path: Path, prefix: str | None) -> int:
        ex = self.executor
        if prefix is not None:
            try:
                params = inspect.signature(ex).parameters.values()
                takes = any(p.name == "prefix" or p.kind is p.VAR_KEYWORD for p in params)
            except (TypeError, ValueError):
                takes = False
            if takes:
                return ex(argv, log_path, self.cancel_event, prefix=prefix)
        return ex(argv, log_path, self.cancel_event)

    # -- commands -----------------------------------------------------------------------------
    def _cli(self, *args) -> list:
        return [self.python, "-m", "landcover.cli", *map(str, args)]

    def _step(self, job: dict, label: str, argv: list, prefix: str | None = None) -> int:
        self.store.append_log(job["id"], f"$ {label}")
        rc = self._call_executor(argv, self.store.log_path(job["id"]), prefix)
        self.store.append_log(job["id"], f"  -> exit code {rc}")
        return rc

    def composite_argv(self, job: dict, tile: str, year: int, month: int) -> list:
        argv = self._cli("composite", "--config", job["config"], "--tiles", tile, "--year", year,
                         "--months", month)
        if job.get("profile"):
            argv += ["--profile", job["profile"]]
        return argv

    @staticmethod
    def lag_offsets(job: dict) -> list[int]:
        """The seasonal model's lag offsets, or ``[]`` for a single-image job."""
        return list((job.get("model") or {}).get("lag_offsets") or [])

    def _mosaic_cache(self, job_id: str) -> Path:
        """Local folder for the window mosaics that consecutive months of a yearly job share (hidden, so the map
        picker skips it)."""
        return self.store.log_path(job_id).parent / ".mosaics"

    def mosaic_argv(self, job: dict, year: int, month: int, *, publish: bool = True,
                    lags: "list[str] | None" = None) -> list:
        folder = self.store.folder(job["id"])
        ym = f"{year}-{month:02d}"
        argv = self._cli("mosaic", "--config", job["config"], "--area", location_arg(folder / "aoi.geojson"),
                         "--from", ym, "--to", ym, "--name", job["name"],
                         "--out-dir", location_arg(self.store.results_dir(job)))
        model = job.get("model")
        if model:
            argv += ["--classify", "--model-run", model["run"], "--model-config", model["config"]]
            if model.get("kind") == "yearly":
                argv += ["--model-kind", "yearly", "--mosaic-cache", str(self._mosaic_cache(job["id"]))]
            if job["options"].get("refine") and model.get("refine_run"):
                argv += ["--refine-run", model["refine_run"]]
                if model.get("builtup_config"):
                    argv += ["--builtup-config", model["builtup_config"]]
            if job["options"].get("urban_greenery") and model.get("kind") == "yearly":
                argv.append("--urban-greenery")
            if lags:
                argv += ["--lag-months", *lags]
            if not publish:     # a partial month (a tile had no scenes) must never become a class map store entry
                argv.append("--no-publish")
        return argv

    def _cleanup_targets(self, job: dict, m: dict) -> list[tuple[int, int]]:
        """The composite months to free once month ``m`` has its class map.

        Single-image: the month itself. Seasonal: the month and its lag months, except what a month still to run
        needs (its anchor, its lags and their fallbacks) and what this run already freed. Lag composites that were
        there before the job and are not part of it are never deleted.
        """
        key = (m["year"], m["month"])
        if (job.get("model") or {}).get("kind") == "yearly":
            planned = {(x["year"], x["month"]) for x in job["months"]}
            with self._lock:
                mine = set(window_months(*key)) & (self._built | planned)
                needed = set()
                for u in job["months"]:
                    uk = (u["year"], u["month"])
                    if uk in self._unfinished and uk != key:
                        needed.update(window_months(*uk))
                return sorted(mine - needed - self._freed)
        offsets = self.lag_offsets(job)
        if not offsets:
            return [key]
        planned = {(x["year"], x["month"]) for x in job["months"]}
        mine = {key}
        for lag in m.get("lags", []):
            ym = (int(lag["month"][:4]), int(lag["month"][4:]))
            if ym in self._built or ym in planned:
                mine.add(ym)
        with self._lock:
            needed: set[tuple[int, int]] = set()
            for u in job["months"]:
                uk = (u["year"], u["month"])
                if uk in self._unfinished and uk != key:
                    needed.add(uk)
                    for k in offsets:
                        needed.update(lag_candidates(*uk, k))
            return sorted(mine - needed - self._freed)

    def _cleanup(self, job: dict, m: dict) -> None:
        """Free the composites once the month's class map exists: delete local ones, evict cache copies of S3 ones."""
        for year, month in self._cleanup_targets(job, m):
            tag = f"{year}-{month:02d}"
            tiles = job["tiles"]
            if (job.get("model") or {}).get("kind") == "yearly":
                planned = {(x["year"], x["month"]) for x in job["months"]}
                if (year, month) not in planned:
                    with self._lock:
                        tiles = [t for t in tiles if (t, year, month) in self._built_tiles]
            try:
                gone = self._composite_delete(tiles, year, month)
            except OSError as e:
                self.store.append_log(job["id"], f"could not delete composites {tag}: {e}")
                continue
            with self._lock:
                self._freed.add((year, month))
            for action in ("deleted", "evicted"):
                sizes = [size for _, size, a in gone if a == action]
                if sizes:
                    what = "file(s)" if action == "deleted" else "cached copy(ies) (S3 objects kept)"
                    self.store.append_log(job["id"], f"cleanup {tag}: {action} {len(sizes)} {what}, freed {sum(sizes) / 1e6:.0f} MB")

    # -- reuse of finished months -----------------------------------------------------------------
    def _store_entry(self, job: dict) -> Ref | None:
        """The class map store entry for this job's polygon and pinned model, or None (no model, store unreadable)."""
        model = job.get("model")
        if not model:
            return None
        try:
            aoi = load_aoi(location_arg(self.store.folder(job["id"]) / "aoi.geojson"))
            refine = model.get("refine_run") if job["options"].get("refine") else None
            variant = (urban_greenery.VARIANT if job["options"].get("urban_greenery") and model.get("kind") == "yearly"
                       else None)
            return classmap_store.entry_ref(aoi.geometry, model["run"], refine, classify_month.CLASSMAP_VERSION,
                                            variant)
        except Exception as e:      # reuse is an optimisation: never let it stop the job
            self.store.append_log(job["id"], f"class map store unavailable, nothing will be reused: {e}")
            return None

    def _copy_from_store(self, entry: Ref, job: dict, year: int, month: int) -> None:
        """Copy the month's stored files into the results folder (stats file last), local or S3."""
        dest = self.store.results_dir(job)
        local = dest.local_path()
        if local is not None:
            classmap_store.copy_entry(entry, year, month, local, job["name"])
            return
        with tempfile.TemporaryDirectory(prefix="reuse-") as tmp:
            for f in classmap_store.copy_entry(entry, year, month, Path(tmp), job["name"]):
                with (dest / f.name).write() as target:
                    shutil.copyfile(f, target)

    def _reuse_month(self, job: dict, m: dict, entry: Ref | None) -> bool:
        """Finish the month from the class map store when it has it. True when the month is done (not saved).

        No composites are built and none are cleaned up. A missing, damaged or unreadable entry is a miss.
        """
        if entry is None:
            return False
        year, month = m["year"], m["month"]
        tag = f"{year}-{month:02d}"
        try:
            if not classmap_store.is_complete(entry, year, month):
                return False
            self._copy_from_store(entry, job, year, month)
        except FileNotFoundError as e:      # stats without its rasters (purged by hand): classify afresh
            self.store.append_log(job["id"], f"{tag}: ignoring damaged class map store entry ({e})")
            return False
        except Exception as e:
            self.store.append_log(job["id"], f"{tag}: class map store not usable ({e!r}); running the month")
            return False
        with self._lock:
            m["tiles"], m["attention"] = {}, False
        self._record_outputs(job, m, f"{job['name']}_{year}{month:02d}")
        with self._lock:
            m["reused"] = True      # last, so a month that fails while reading its stats is never tagged
        self._set(job, m, "done", "reused existing class map", save=False)
        self.store.append_log(job["id"], f"{tag}: reused class map from {location_arg(entry)}")
        if m["attention"]:
            self.store.append_log(job["id"], f"ATTENTION {tag}: more than {ATTENTION_BAD_PCT:.0f}% of the "
                                             f"polygon is nodata or fallback")
        return True

    # -- one month, two lanes -----------------------------------------------------------------
    def _finish(self, job: dict, m: dict) -> None:
        """Save a month that reached a final outcome and log its summary line."""
        with self._lock:
            self._unfinished.discard((m["year"], m["month"]))
        self._save(job)
        self.store.append_log(job["id"], f"{m['year']}-{m['month']:02d}: {m['status']}"
                                         + (f" ({m['reason']})" if m["reason"] else ""))

    def _download_month(self, job: dict, m: dict) -> bool:
        """Download lane: build the missing composites. True when the month is ``ready`` for the classifier.

        A month that failed or has no scenes at all is finalised here (status set, not saved). On cancel
        the month is left as it is; the job's final bookkeeping resets it.
        """
        year, month = m["year"], m["month"]
        tag = f"{year}-{month:02d}"
        with self._lock:
            m["tiles"], m["reason"], m["attention"] = {}, None, False
            m.pop("reused", None)
            m.pop("lags", None)
        self._set(job, m, "downloading")
        for tile in job["tiles"]:
            if self._composite_exists(tile, year, month):
                with self._lock:
                    m["tiles"][tile] = "cached"
                continue
            rc = self._step(job, f"composite {tile} {tag}", self.composite_argv(job, tile, year, month),
                            prefix=f"dl {tag}")
            if self.cancel_event.is_set():
                return False
            if rc != 0:
                with self._lock:
                    m["tiles"][tile] = "failed"
                    m["status"], m["reason"] = "failed", f"composite for tile {tile} failed (exit code {rc})"
                return False
            with self._lock:
                m["tiles"][tile] = "built" if self._composite_exists(tile, year, month) else "no_scenes"
        if (job.get("model") or {}).get("kind") == "yearly":
            missing = [tile for tile, status in m["tiles"].items() if status == "no_scenes"]
            if missing:
                self._set(job, m, "failed", f"yearly window: no scenes for {tag}, tile(s) {', '.join(missing)}",
                          save=False)
                return False
            for ly, lm in window_months(year, month):
                if (ly, lm) == (year, month):
                    continue
                outcome, detail = self._ensure_composites(job, m, ly, lm, "yearly window")
                if outcome == "cancelled":
                    return False
                if outcome == "failed":
                    self._set(job, m, "failed", detail, save=False)
                    return False
                if outcome == "no_scenes":
                    self._set(job, m, "failed", f"yearly window: no scenes for {ly}-{lm:02d}, tile {detail}",
                              save=False)
                    return False
        elif all(s == "no_scenes" for s in m["tiles"].values()):
            self._set(job, m, "skipped", "no scenes available for any tile", save=False)
            return False
        if self.lag_offsets(job) and not self._fetch_lags(job, m):
            return False
        self._set(job, m, "ready")
        return True

    def _ensure_composites(self, job: dict, m: dict, year: int, month: int, label: str) -> tuple[str, str]:
        """Make sure every tile has the composite of (year, month): reuse the cached ones, build the rest.

        ("ok", "") when all tiles have it, ("no_scenes", tile) at the first tile with no scenes (the rest are not
        built: the month is unusable as a lag anyway), ("failed", reason) when a build step fails, ("cancelled", "").
        """
        tag = f"{year}-{month:02d}"
        for tile in job["tiles"]:
            if self._composite_exists(tile, year, month):
                continue
            rc = self._step(job, f"composite {tile} {tag} ({label})", self.composite_argv(job, tile, year, month),
                            prefix=f"dl {m['year']}-{m['month']:02d}")
            if self.cancel_event.is_set():
                return "cancelled", ""
            if rc != 0:
                return "failed", f"composite for tile {tile} {tag} ({label}) failed (exit code {rc})"
            if not self._composite_exists(tile, year, month):
                return "no_scenes", tile
            with self._lock:
                self._built.add((year, month))
                self._built_tiles.add((tile, year, month))
        return "ok", ""

    def _fetch_lags(self, job: dict, m: dict) -> bool:
        """Seasonal jobs: have the lag composites (M-k, else M-k-1, else M-k+1 for each offset) and record them.

        True when every lag has a usable month. Otherwise the month is finalised as failed (status set, not saved)
        with the reason, and False is returned; on cancel the month is left as it is.
        """
        year, month = m["year"], m["month"]
        lags = []
        for k in self.lag_offsets(job):
            candidates = lag_candidates(year, month, k)
            for i, (ly, lm) in enumerate(candidates):
                outcome, detail = self._ensure_composites(job, m, ly, lm, f"lag M-{k}" if i == 0 else f"lag M-{k}, fallback")
                if outcome == "cancelled":
                    return False
                if outcome == "failed":
                    with self._lock:
                        m["status"], m["reason"] = "failed", detail
                    return False
                if outcome == "ok":
                    lags.append({"offset": k, "month": f"{ly}{lm:02d}", "fallback": i > 0})
                    break
            else:
                names = [f"{y}-{mo:02d}" for y, mo in candidates]
                with self._lock:
                    m["status"] = "failed"
                    m["reason"] = (f"no usable lag composite for M-{k} ({names[0]}): "
                                   f"no scenes for {names[0]}, {names[1]} or {names[2]}")
                return False
        with self._lock:
            m["lags"] = lags
        return True

    def _record_outputs(self, job: dict, m: dict, stem: str) -> None:
        """Fill the month's ``stats``, ``attention`` and ``outputs`` from the files now in the results folder."""
        folder = self.store.results_dir(job)
        stats_path = folder / f"{stem}.stats.json"
        if stats_path.exists():
            st = stats_path.read_json()
            with self._lock:
                m["stats"] = {k: st[k] for k in ("pct_clean", "pct_fallback", "pct_nodata", "pixels_in_polygon")
                              if k in st}
                m["attention"] = (st.get("pct_fallback", 0) + st.get("pct_nodata", 0)) > ATTENTION_BAD_PCT
        with self._lock:
            m["outputs"] = {k: f for k, f in (("quality", f"{stem}_quality.tif"), ("class_map", f"{stem}_class.tif"),
                                              ("urban_class_map", f"{stem}{urban_greenery.CLASS_SUFFIX}"))
                            if (folder / f).exists()}

    def _classify_month(self, job: dict, m: dict) -> None:
        """Classify lane: mosaic + classify a ``ready`` month, collect stats/outputs, then clean up."""
        year, month = m["year"], m["month"]
        tag = f"{year}-{month:02d}"
        missing = [t for t, s in m["tiles"].items() if s == "no_scenes"]
        lags = [x["month"] for x in m.get("lags", [])]
        rc = self._step(job, f"mosaic {tag}", self.mosaic_argv(job, year, month, publish=not missing, lags=lags),
                        prefix=f"cls {tag}")
        if self.cancel_event.is_set():
            return
        if rc != 0:
            self._set(job, m, "failed", f"mosaic/classify failed (exit code {rc})", save=False)
            return
        self._record_outputs(job, m, f"{job['name']}_{year}{month:02d}")
        with self._lock:
            if missing:
                m["status"], m["reason"] = "partial", f"no scenes for tile(s) {', '.join(missing)}"
            else:
                m["status"] = "done"
        if (m["status"] in FINAL_MONTH and not job["options"].get("keep_composites")
                and not self.cancel_event.is_set()):     # a cancelled job keeps every composite
            self._cleanup(job, m)
        if m["attention"]:
            self.store.append_log(job["id"], f"ATTENTION {tag}: more than {ATTENTION_BAD_PCT:.0f}% of the "
                                             f"polygon is nodata or fallback")

    def _crashed(self, job: dict, m: dict, e: Exception) -> None:
        """A bug or a vanished file in one month must not lose the others."""
        log.exception("month %d-%02d crashed", m["year"], m["month"])
        self.store.append_log(job["id"], f"ERROR {m['year']}-{m['month']:02d}: {e!r}")
        self._set(job, m, "failed", f"unexpected error: {e}", save=False)

    def _produce(self, job: dict, handoff: queue.Queue) -> None:
        """Download lane thread. Hands each ready month to the classifier, one month of lookahead at most.

        Always ends with a ``None`` sentinel so the consumer never waits forever.
        """
        try:
            entry = self._store_entry(job)
            for m in job["months"]:
                if m["status"] in FINAL_MONTH or (m["status"] == "skipped" and m.get("future")):
                    continue
                if self.cancel_event.is_set():
                    break
                if results_dir_problem(self.store.results_dir(job)):
                    self._set(job, m, "failed", f"output folder unavailable: {self.store.location_str(self.store.results_dir(job))}")
                    self._finish(job, m)
                    continue
                try:
                    if self._reuse_month(job, m, entry):
                        self._finish(job, m)
                        continue
                except Exception as e:
                    self._crashed(job, m, e)
                    self._finish(job, m)
                    continue
                started = threading.Event()
                try:
                    ready = self._download_month(job, m)
                except Exception as e:
                    self._crashed(job, m, e)
                    ready = False
                if self.cancel_event.is_set():
                    break
                if not ready:
                    self._finish(job, m)
                    continue
                handoff.put((m, started))
                while not started.wait(0.1):     # lookahead: stay behind until the classifier has taken it
                    if self.cancel_event.is_set():
                        return
        finally:
            handoff.put(None)

    def _consume(self, job: dict, handoff: queue.Queue) -> None:
        """Classify lane (the worker thread): take ready months in order until the producer is done."""
        while True:
            item = handoff.get()
            if item is None:
                return
            m, started = item
            if self.cancel_event.is_set():
                started.set()
                continue
            if results_dir_problem(self.store.results_dir(job)):   # may have vanished while it downloaded
                started.set()
                self._set(job, m, "failed", f"output folder unavailable: {self.store.location_str(self.store.results_dir(job))}")
                self._finish(job, m)
                continue
            self._set(job, m, "classifying")
            started.set()
            try:
                self._classify_month(job, m)
            except Exception as e:
                self._crashed(job, m, e)
            if self.cancel_event.is_set():
                continue
            self._finish(job, m)

    # -- one job ------------------------------------------------------------------------------
    def run_job(self, job_id: str) -> dict:
        """Run (or resume) a job: months that are done or partial are kept, all others are (re)done.

        Downloads run one month ahead of classification in a background thread.
        """
        self.cancel_event.clear()
        job = self.store.load(job_id)
        with self._lock:
            job.update(status="running", started=job["started"] or _now(), finished=None)
            self.store.save(job)
        self.store.append_log(job_id, f"job started: {len(job['months'])} month(s), tiles {', '.join(job['tiles'])}")
        syncing = threading.Event()
        syncer = threading.Thread(target=self._sync_log_loop, args=(job_id, syncing), name="job-log-sync", daemon=True)
        syncer.start()
        mosaics = self._mosaic_cache(job_id)
        shutil.rmtree(mosaics, ignore_errors=True)     # composites may have changed since an earlier run
        try:
            return self._run(job_id, job)
        finally:
            shutil.rmtree(mosaics, ignore_errors=True)
            syncing.set()
            syncer.join()
            self.store.sync_log(job_id)       # the final upload, after the closing log line

    def _sync_log_loop(self, job_id: str, stop: threading.Event) -> None:
        """While a job runs on remote storage, upload its log every few seconds (no-op for local jobs)."""
        while not stop.wait(LOG_SYNC_SECONDS):
            self.store.sync_log(job_id)

    def _run(self, job_id: str, job: dict) -> dict:
        with self._lock:
            self._freed, self._built, self._built_tiles = set(), set(), set()
            self._unfinished = {(m["year"], m["month"]) for m in job["months"]
                                if m["status"] not in FINAL_MONTH and not (m["status"] == "skipped" and m.get("future"))}
        handoff: queue.Queue = queue.Queue()
        producer = threading.Thread(target=self._produce, args=(job, handoff), name="job-download", daemon=True)
        producer.start()
        try:
            self._consume(job, handoff)
        finally:
            producer.join()
        if self.cancel_event.is_set():   # both in-flight months go back to waiting; composites stay
            with self._lock:
                for m in job["months"]:
                    if m["status"] in IN_FLIGHT_MONTH:
                        m["status"], m["reason"] = "waiting", "cancelled"
        counts = {s: sum(m["status"] == s for m in job["months"])
                  for s in ("done", "partial", "failed", "skipped", "waiting")}
        counts["attention"] = sum(bool(m["attention"]) for m in job["months"])
        with self._lock:
            job["summary"] = counts
            if self.cancel_event.is_set():
                job["status"] = "cancelled"
            else:
                job["status"] = "failed" if counts["failed"] else "done"
            job["finished"] = _now()
            self.store.save(job)
        self.store.append_log(job_id, f"job {job['status']}: {counts}")
        return job


class JobQueue:
    """One worker thread, one job at a time, in submission order."""

    def __init__(self, runner: JobRunner):
        self.runner = runner
        self.store = runner.store
        self._q: queue.Queue = queue.Queue()
        self._pending: list[str] = []
        self._current: str | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Mark jobs left running by a previous server as interrupted, re-queue queued ones, start the worker."""
        self.store.mark_interrupted()
        for j in sorted(self.store.list(), key=lambda j: j["created"]):
            if j["status"] == "queued":
                self._enqueue(j["id"])
        self._thread = threading.Thread(target=self._work, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._q.put(None)
        self.runner.cancel_event.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _enqueue(self, job_id: str) -> None:
        with self._lock:
            self._pending.append(job_id)
        self._q.put(job_id)

    def submit(self, aoi: dict, plan: dict, **kw) -> dict:
        job = self.store.create(aoi, plan, **kw)
        self._enqueue(job["id"])
        return job

    def resume(self, job_id: str) -> dict:
        """Re-queue a failed, cancelled or interrupted job; only its unfinished months will run."""
        job = self.store.load(job_id)
        if job["status"] in ("queued", "running"):
            raise JobError(f"job {job_id} is already {job['status']}")
        job["status"] = "queued"
        self.store.save(job)
        self.store.append_log(job_id, "resume requested")
        self.store.sync_log(job_id)
        self._enqueue(job_id)
        return job

    def cancel(self, job_id: str) -> dict:
        job = self.store.load(job_id)
        if job["status"] == "running" and self._current == job_id:
            self.runner.cancel_event.set()        # the worker finishes the bookkeeping
            return job
        if job["status"] == "queued":
            with self._lock:
                if job_id in self._pending:
                    self._pending.remove(job_id)
            job["status"] = "cancelled"
            self.store.save(job)
            self.store.append_log(job_id, "cancelled while queued")
            self.store.sync_log(job_id)
            return job
        raise JobError(f"job {job_id} is {job['status']}; nothing to cancel")

    def position(self, job_id: str) -> int | None:
        with self._lock:
            return self._pending.index(job_id) + 1 if job_id in self._pending else None

    def wait_idle(self, timeout: float = 30) -> bool:
        """Block until the queue is empty and nothing runs (for tests and shutdown)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if not self._pending and self._current is None and self._q.empty():
                    return True
            time.sleep(0.02)
        return False

    def _work(self) -> None:
        while True:
            job_id = self._q.get()
            if job_id is None:
                return
            with self._lock:
                if job_id not in self._pending:   # cancelled while queued
                    continue
                self._pending.remove(job_id)
                self._current = job_id
            try:
                self.runner.run_job(job_id)
            except Exception:
                log.exception("job %s crashed", job_id)
                try:
                    j = self.store.load(job_id)
                    j["status"] = "failed"
                    self.store.save(j)
                except JobError:
                    pass
            finally:
                with self._lock:
                    self._current = None
