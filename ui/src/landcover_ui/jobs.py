"""Persistent job store and sequential job runner.

A job lives in its own folder under the jobs root::

    <root>/<job id>/aoi.geojson   the exact polygon the job was started with
                    job.json      dates, month plan, tiles, projection, model, options, per-month status
                    job.log       runner messages plus the streamed output of every step

Per month the runner runs, as subprocesses of the ``landcover`` CLI: ``composite`` for every tile whose
composite is not cached, then ``mosaic --classify`` (buffered mosaic, predict classes only, mask and crop).
Nothing from the pipeline is imported, so the runner works the same on Windows and in tests with fake steps.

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
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

log = logging.getLogger("landcover_ui.jobs")

ATTENTION_BAD_PCT = 20.0           # same threshold as the pipeline's composite report
FINAL_MONTH = ("done", "partial")  # months resume leaves alone
IN_FLIGHT_MONTH = ("downloading", "ready", "classifying", "running")  # reset to waiting on restart

# executor(argv, log_path, cancel_event, prefix=None) -> exit code. Appends the step's output to ``log_path``,
# each streamed line starting with ``prefix`` when given. Executors that don't take a prefix still work.
Executor = Callable[..., int]


def default_jobs_root() -> Path:
    from landcover.paths import local_dir
    root = local_dir("jobs")
    if root is None:
        raise RuntimeError("the jobs location is not on local storage (S3 jobs arrive with the UI storage work)")
    return root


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
    env = dict(os.environ, PYTHONUNBUFFERED="1")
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


def validate_output_parent(raw: str) -> Path:
    """The chosen results parent folder, resolved and proven writable; created when only its parent exists.

    Raises ``JobError`` with a message for the user on any problem. Nothing is left behind on failure.
    """
    raw = (raw or "").strip()
    if not raw:
        raise JobError("results folder is empty")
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
    try:
        probe = p / f".write-test-{os.getpid()}-{threading.get_ident()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as e:
        if created:
            try:
                p.rmdir()
            except OSError:
                pass
        raise JobError(f"cannot write to the results folder {p}: {e.strerror or e}")
    return p


def results_dir_problem(folder: Path) -> str | None:
    """Why ``folder`` can't take results right now (missing, not a folder, not writable), or None if it can."""
    try:
        if not folder.is_dir():
            return "folder not found"
        probe = folder / f".write-test-{os.getpid()}-{threading.get_ident()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as e:
        return e.strerror or str(e)
    return None


class JobStore:
    """Reads and writes job folders. All writes of job.json are atomic and serialised."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else default_jobs_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def folder(self, job_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", job_id) or job_id.startswith("."):
            raise JobError(f"invalid job id {job_id!r}")
        return self.root / job_id

    def results_dir(self, job: dict) -> Path:
        """Where a job's per-month outputs live: its ``output_dir``, or its own folder for older jobs."""
        out = job.get("output_dir")
        return Path(out) if out else self.folder(job["id"])

    def create(self, aoi: dict, plan: dict, *, name: str, config: Path, model: dict | None = None,
               profile: str | None = None, options: dict | None = None,
               output_parent: str | Path | None = None) -> dict:
        """New queued job. ``aoi`` is the normalised GeoJSON, ``plan`` the plan dict (tiles, months, ...).

        ``output_parent`` is the folder chosen for the results; they go to ``<output_parent>/<job id>``.
        Without it the results stay in the job's own folder.
        """
        with self._lock:
            parent = validate_output_parent(str(output_parent)) if output_parent else None
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            job_id, n = f"{name}_{stamp}", 1
            while self.folder(job_id).exists() or (parent and (parent / job_id).exists()):
                n += 1
                job_id = f"{name}_{stamp}-{n}"
            folder = self.folder(job_id)
            out = parent / job_id if parent else folder.resolve()
            try:
                out.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise JobError(f"cannot create the results folder {out}: {e.strerror or e}")
            folder.mkdir(parents=True, exist_ok=True)
            aoi_text = json.dumps(aoi)
            (folder / "aoi.geojson").write_text(aoi_text, encoding="utf-8")
            if out != folder.resolve():
                (out / "aoi.geojson").write_text(aoi_text, encoding="utf-8")
            months = [{"year": m["year"], "month": m["month"],
                       "status": "skipped" if m.get("future") else "waiting",
                       "reason": "month is in the future" if m.get("future") else None,
                       "future": bool(m.get("future")), "attention": False,
                       "tiles": {}, "stats": None, "outputs": {}} for m in plan["months"]]
            job = {"id": job_id, "name": name, "status": "queued", "created": _now(), "started": None,
                   "finished": None, "output_dir": str(out), "config": str(config), "profile": profile, "model": model,
                   "options": options or {},
                   "date_from": plan.get("date_from"), "date_to": plan.get("date_to"),
                   "months_mode": plan.get("months_mode") or "range",
                   "projection": plan["projection"],
                   "tiles": [t["tile"] for t in plan["tiles"]["selected"]],
                   "plan": plan, "months": months, "summary": None}
            self.save(job)
            (folder / "job.log").touch()
            return job

    def save(self, job: dict) -> None:
        with self._lock:
            path = self.folder(job["id"]) / "job.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
            # On Windows os.replace raises "Access is denied" while another handle (the UI polling
            # job.json, antivirus, the indexer) has the target open: retry briefly.
            for attempt in range(40):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 39:
                        raise
                    time.sleep(0.05)

    def load(self, job_id: str) -> dict:
        path = self.folder(job_id) / "job.json"
        with self._lock:
            if not path.exists():
                raise JobError(f"no such job {job_id!r}")
            job = json.loads(path.read_text(encoding="utf-8"))
        job.setdefault("months_mode", "range")      # jobs from before the mode existed
        return job

    def list(self) -> list[dict]:
        """All jobs, newest first, without the bulky plan."""
        out = []
        for p in self.root.glob("*/job.json"):
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            j.pop("plan", None)
            j.setdefault("months_mode", "range")
            out.append(j)
        return sorted(out, key=lambda j: (j["created"], j["id"]), reverse=True)

    def log_path(self, job_id: str) -> Path:
        return self.folder(job_id) / "job.log"

    def read_log(self, job_id: str, offset: int = 0) -> tuple[str, int]:
        """(text from byte ``offset``, new offset) so a client can poll for the tail."""
        p = self.log_path(job_id)
        if not p.exists():
            return "", 0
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
                changed.append(job["id"])
        return changed


def _default_composite_exists(tile: str, year: int, month: int) -> bool:
    from landcover.paths import composite_path
    return composite_path(tile, year, month).exists()


def _default_composite_delete(tiles: list[str], year: int, month: int) -> list[tuple[Path, int]]:
    from landcover.composite_io import delete_month_composites
    return delete_month_composites(tiles, year, month)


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

    def mosaic_argv(self, job: dict, year: int, month: int) -> list:
        folder = self.store.folder(job["id"])
        ym = f"{year}-{month:02d}"
        argv = self._cli("mosaic", "--config", job["config"], "--area", folder / "aoi.geojson", "--from", ym,
                         "--to", ym, "--name", job["name"], "--out-dir", self.store.results_dir(job))
        model = job.get("model")
        if model:
            argv += ["--classify", "--model-run", model["run"], "--model-config", model["config"]]
            if job["options"].get("refine") and model.get("refine_run"):
                argv += ["--refine-run", model["refine_run"]]
                if model.get("builtup_config"):
                    argv += ["--builtup-config", model["builtup_config"]]
        return argv

    def _cleanup(self, job: dict, year: int, month: int) -> None:
        """Delete the month's composites (and their sidecars) once its class map exists."""
        tag = f"{year}-{month:02d}"
        try:
            gone = self._composite_delete(job["tiles"], year, month)
        except OSError as e:
            self.store.append_log(job["id"], f"could not delete composites {tag}: {e}")
            return
        mb = sum(size for _, size in gone) / 1e6
        self.store.append_log(job["id"], f"cleanup {tag}: deleted {len(gone)} file(s), freed {mb:.0f} MB")

    # -- one month, two lanes -----------------------------------------------------------------
    def _finish(self, job: dict, m: dict) -> None:
        """Save a month that reached a final outcome and log its summary line."""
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
        if all(s == "no_scenes" for s in m["tiles"].values()):
            self._set(job, m, "skipped", "no scenes available for any tile", save=False)
            return False
        self._set(job, m, "ready")
        return True

    def _classify_month(self, job: dict, m: dict) -> None:
        """Classify lane: mosaic + classify a ``ready`` month, collect stats/outputs, then clean up."""
        year, month = m["year"], m["month"]
        tag = f"{year}-{month:02d}"
        missing = [t for t, s in m["tiles"].items() if s == "no_scenes"]
        rc = self._step(job, f"mosaic {tag}", self.mosaic_argv(job, year, month), prefix=f"cls {tag}")
        if self.cancel_event.is_set():
            return
        if rc != 0:
            self._set(job, m, "failed", f"mosaic/classify failed (exit code {rc})", save=False)
            return
        stem = f"{job['name']}_{year}{month:02d}"
        folder = self.store.results_dir(job)
        stats_path = folder / f"{stem}.stats.json"
        if stats_path.exists():
            st = json.loads(stats_path.read_text(encoding="utf-8"))
            with self._lock:
                m["stats"] = {k: st[k] for k in ("pct_clean", "pct_fallback", "pct_nodata", "pixels_in_polygon")
                              if k in st}
                m["attention"] = (st.get("pct_fallback", 0) + st.get("pct_nodata", 0)) > ATTENTION_BAD_PCT
        with self._lock:
            m["outputs"] = {k: f for k, f in (("quality", f"{stem}_quality.tif"), ("class_map", f"{stem}_class.tif"))
                            if (folder / f).exists()}
            if missing:
                m["status"], m["reason"] = "partial", f"no scenes for tile(s) {', '.join(missing)}"
            else:
                m["status"] = "done"
        if (m["status"] in FINAL_MONTH and not job["options"].get("keep_composites")
                and not self.cancel_event.is_set()):     # a cancelled job keeps every composite
            self._cleanup(job, year, month)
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
            for m in job["months"]:
                if m["status"] in FINAL_MONTH or (m["status"] == "skipped" and m.get("future")):
                    continue
                if self.cancel_event.is_set():
                    break
                if results_dir_problem(self.store.results_dir(job)):
                    self._set(job, m, "failed", f"output folder unavailable: {self.store.results_dir(job)}")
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
                self._set(job, m, "failed", f"output folder unavailable: {self.store.results_dir(job)}")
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
