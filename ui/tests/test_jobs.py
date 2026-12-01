import json
import shutil
import sys
import tempfile
from pathlib import Path
import threading
import time

import pytest

from landcover_ui.jobs import JobError, JobQueue, JobRunner, JobStore, subprocess_executor

AOI = {"type": "Polygon", "coordinates": [[[33.5, 31.5], [33.6, 31.5], [33.6, 31.6], [33.5, 31.5]]]}


def make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV", "36RVV"), future=()):
    return {"projection": {"epsg": 32636, "resolution_m": 10},
            "tiles": {"selected": [{"tile": t, "epsg": 32636} for t in tiles], "redundant": []},
            "months": [{"year": y, "month": m, "future": (y, m) in future} for y, m in months]}


class Fake:
    """Stands in for the landcover CLI: records every step and fakes its effects on disk."""

    def __init__(self, root, cached=(), no_scenes=(), fail_composite=(), fail_mosaic=(), bad_pct=None):
        self.root = root
        self.cached = set(cached)               # (tile, year, month) with a cached composite
        self.no_scenes = set(no_scenes)         # composite succeeds but produces nothing
        self.fail_composite = set(fail_composite)
        self.fail_mosaic = set(fail_mosaic)     # (year, month)
        self.bad_pct = bad_pct or {}            # (year, month) -> pct_fallback
        self.calls = []
        self.mosaic_args = []
        self.out_dirs = []
        self.block = None                       # optional Event a step waits on (or until cancelled)

    def exists(self, tile, year, month):
        return (tile, year, month) in self.cached

    def delete(self, tiles, year, month):
        gone = [(t, year, month) for t in tiles]
        self.deleted.extend(gone)
        return [(Path(f"{t}.tif"), 1_000_000, "deleted") for t, _, _ in gone]

    def __call__(self, argv, log_path, cancel):
        args = argv[3:]
        cmd = args[0]
        opt = {a: args[i + 1] for i, a in enumerate(args) if a.startswith("--") and i + 1 < len(args)}
        with open(log_path, "ab") as fh:
            fh.write(f"fake {cmd}\n".encode())
        if self.block is not None:
            while not cancel.is_set() and not self.block.is_set():
                time.sleep(0.01)
            if cancel.is_set():
                return -15
        if cmd == "composite":
            tile, year, month = opt["--tiles"], int(opt["--year"]), int(opt["--months"])
            self.calls.append(("composite", tile, year, month))
            if (tile, year, month) in self.fail_composite:
                return 1
            if (tile, year, month) not in self.no_scenes:
                self.cached.add((tile, year, month))
            return 0
        year, month = map(int, opt["--from"].split("-"))
        self.calls.append(("mosaic", year, month))
        self.mosaic_args.append(args)
        if (year, month) in self.fail_mosaic:
            return 1
        self.out_dirs.append(opt["--out-dir"])
        out = Path(opt["--out-dir"])
        stem = f"{opt['--name']}_{year}{month:02d}"
        fb = self.bad_pct.get((year, month), 2.0)
        (out / f"{stem}.stats.json").write_text(json.dumps(
            {"pct_clean": 100 - fb, "pct_fallback": fb, "pct_nodata": 0.0, "pixels_in_polygon": 100}))
        (out / f"{stem}_quality.tif").write_bytes(b"x")
        (out / f"{stem}_class.tif").write_bytes(b"x")
        return 0

    def months_run(self, kind):
        return [(c[-2], c[-1]) if kind == "composite" else (c[1], c[2]) for c in self.calls if c[0] == kind]


@pytest.fixture
def env(tmp_path):
    store = JobStore(tmp_path / "jobs")

    def build(**kw):
        fake = Fake(store.local_root, **kw)
        fake.deleted = []
        return fake, JobRunner(store, executor=fake, composite_exists=fake.exists,
                               composite_delete=fake.delete)
    return store, build


def new_job(store, plan=None, name="field", **kw):
    return store.create(AOI, plan or make_plan(), name=name, config="cfg.yaml",
                        model={"run": "r1", "config": "v2.yaml"}, **kw)


def test_job_folder_holds_polygon_description_and_log(env):
    store, build = env
    fake, runner = build()
    job = new_job(store)
    runner.run_job(job["id"])
    folder = store.folder((job["id"])).local_path()
    assert json.loads((folder / "aoi.geojson").read_text()) == AOI
    desc = json.loads((folder / "job.json").read_text())
    assert desc["status"] == "done" and desc["tiles"] == ["36RUV", "36RVV"] and desc["projection"]["epsg"] == 32636
    assert [m["status"] for m in desc["months"]] == ["done"] * 3
    assert desc["months"][0]["outputs"] == {"quality": "field_202401_quality.tif", "class_map": "field_202401_class.tif"}
    log = (folder / "job.log").read_text()
    assert "fake composite" in log and "fake mosaic" in log and "job done" in log


def test_months_processed_completely_in_order(env):
    store, build = env
    fake, runner = build()
    runner.run_job(new_job(store)["id"])
    order = [(c[0], c[-1] if c[0] == "composite" else c[2]) for c in fake.calls]
    # tile composites of a month, then its mosaic, before the next month starts
    assert order == [("composite", 1)] * 2 + [("mosaic", 1)] + [("composite", 2)] * 2 + [("mosaic", 2)] \
        + [("composite", 3)] * 2 + [("mosaic", 3)]


def test_cached_composites_are_not_rebuilt(env):
    store, build = env
    fake, runner = build(cached={("36RUV", 2024, m) for m in (1, 2, 3)})
    runner.run_job(new_job(store)["id"])
    assert {c[1] for c in fake.calls if c[0] == "composite"} == {"36RVV"}


def test_all_composites_deleted_after_a_done_month_even_cached_ones(env):
    store, build = env
    fake, runner = build(cached={("36RUV", 2024, 1)})
    job = runner.run_job(new_job(store)["id"])
    assert len(fake.deleted) == 6 and ("36RUV", 2024, 1) in fake.deleted
    assert "cleanup 2024-01: deleted 2 file(s), freed 2 MB" in (store.folder((job["id"])).local_path() / "job.log").read_text()


def test_composites_deleted_after_a_partial_month(env):
    store, build = env
    fake, runner = build(no_scenes={("36RVV", 2024, 1)})
    job = runner.run_job(new_job(store)["id"])
    assert job["months"][0]["status"] == "partial"
    assert ("36RUV", 2024, 1) in fake.deleted


def test_nothing_deleted_when_keep_composites(env):
    store, build = env
    fake, runner = build()
    runner.run_job(new_job(store, options={"refine": False, "keep_composites": True})["id"])
    assert fake.deleted == []


def test_nothing_deleted_for_skipped_month(env):
    store, build = env
    fake, runner = build(no_scenes={(t, 2024, 1) for t in ("36RUV", "36RVV")})
    runner.run_job(new_job(store)["id"])
    assert not any(d[1:] == (2024, 1) for d in fake.deleted)


def test_nothing_deleted_on_cancel(env):
    store, build = env
    fake, runner = build()
    fake.block = threading.Event()
    job = new_job(store)
    t = threading.Thread(target=runner.run_job, args=(job["id"],))
    t.start()
    time.sleep(0.2)
    runner.cancel_event.set()
    t.join(5)
    assert fake.deleted == []


def test_composites_are_kept_when_the_mosaic_fails(env):
    store, build = env
    fake, runner = build(fail_mosaic={(2024, 2)})
    runner.run_job(new_job(store)["id"])
    assert not any(d[1:] == (2024, 2) for d in fake.deleted)


def test_failing_month_is_marked_and_the_rest_finish(env):
    store, build = env
    fake, runner = build(fail_composite={("36RVV", 2024, 2)})
    job = runner.run_job(new_job(store)["id"])
    assert [m["status"] for m in job["months"]] == ["done", "failed", "done"]
    assert "36RVV" in job["months"][1]["reason"]
    assert job["status"] == "failed" and job["summary"]["failed"] == 1 and job["summary"]["done"] == 2
    assert ("mosaic", 2024, 2) not in fake.calls


def test_mosaic_failure_fails_only_that_month(env):
    store, build = env
    fake, runner = build(fail_mosaic={(2024, 1)})
    job = runner.run_job(new_job(store)["id"])
    assert [m["status"] for m in job["months"]] == ["failed", "done", "done"]


def test_tile_without_scenes_gives_partial_month_with_reason(env):
    store, build = env
    fake, runner = build(no_scenes={("36RVV", 2024, 2)})
    job = runner.run_job(new_job(store)["id"])
    m = job["months"][1]
    assert m["status"] == "partial" and "36RVV" in m["reason"] and m["tiles"]["36RVV"] == "no_scenes"
    assert m["outputs"]["class_map"] and job["status"] == "done"


def test_month_with_no_scenes_anywhere_is_skipped(env):
    store, build = env
    fake, runner = build(no_scenes={("36RUV", 2024, 2), ("36RVV", 2024, 2)})
    job = runner.run_job(new_job(store)["id"])
    assert job["months"][1]["status"] == "skipped" and ("mosaic", 2024, 2) not in fake.calls
    assert job["months"][2]["status"] == "done"


def test_future_months_are_skipped_not_run(env):
    store, build = env
    fake, runner = build()
    job = runner.run_job(new_job(store, make_plan(future={(2024, 3)}))["id"])
    assert job["months"][2]["status"] == "skipped" and job["months"][2]["future"]
    assert ("mosaic", 2024, 3) not in fake.calls


def test_attention_flag_over_twenty_percent(env):
    store, build = env
    fake, runner = build(bad_pct={(2024, 2): 25.0, (2024, 3): 20.0})
    job = runner.run_job(new_job(store)["id"])
    assert [m["attention"] for m in job["months"]] == [False, True, False]  # exactly 20% is not over
    assert job["summary"]["attention"] == 1
    assert "ATTENTION 2024-02" in store.read_log(job["id"])[0]


def test_model_and_refine_options_reach_the_mosaic_command(env):
    store, build = env
    fake, runner = build()
    job = store.create(AOI, make_plan(), name="f", config="cfg.yaml", profile="work",
                       model={"run": "r1", "config": "v2.yaml", "refine_run": "r2",
                              "builtup_config": "b.yaml"}, options={"refine": True})
    argv = runner.mosaic_argv(job, 2024, 1)
    assert argv[argv.index("--model-run") + 1] == "r1" and "--classify" in argv
    assert argv[argv.index("--refine-run") + 1] == "r2" and "--builtup-config" in argv
    assert argv[argv.index("--from") + 1] == "2024-01" == argv[argv.index("--to") + 1]
    assert runner.composite_argv(job, "36RUV", 2024, 1)[-2:] == ["--profile", "work"]
    job["options"] = {"refine": False}
    assert "--refine-run" not in runner.mosaic_argv(job, 2024, 1)


def test_second_job_waits_in_the_queue(env):
    store, build = env
    fake, runner = build()
    fake.block = threading.Event()
    q = JobQueue(runner)
    q.start()
    try:
        a = q.submit(AOI, make_plan(((2024, 1),)), name="a", config="c.yaml")
        b = q.submit(AOI, make_plan(((2024, 1),)), name="b", config="c.yaml")
        deadline = time.monotonic() + 5
        while store.load(a["id"])["status"] != "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert store.load(a["id"])["status"] == "running"
        assert store.load(b["id"])["status"] == "queued" and q.position(b["id"]) == 1
        fake.block.set()
        assert q.wait_idle()
        assert store.load(a["id"])["status"] == store.load(b["id"])["status"] == "done"
        assert store.load(a["id"])["finished"] <= store.load(b["id"])["started"]
    finally:
        q.stop()


def test_cancel_running_job_stops_step_and_leaves_month_unfinished(env):
    store, build = env
    fake, runner = build()
    fake.block = threading.Event()
    q = JobQueue(runner)
    q.start()
    try:
        job = q.submit(AOI, make_plan(), name="a", config="c.yaml")
        deadline = time.monotonic() + 5
        while store.load(job["id"])["status"] != "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        q.cancel(job["id"])
        assert q.wait_idle()
        j = store.load(job["id"])
        assert j["status"] == "cancelled"
        assert [m["status"] for m in j["months"]] == ["waiting"] * 3
    finally:
        q.stop()


def test_cancel_queued_job_never_runs(env):
    store, build = env
    fake, runner = build()
    fake.block = threading.Event()
    q = JobQueue(runner)
    q.start()
    try:
        a = q.submit(AOI, make_plan(((2024, 1),)), name="a", config="c.yaml")
        b = q.submit(AOI, make_plan(((2024, 1),)), name="b", config="c.yaml")
        q.cancel(b["id"])
        fake.block.set()
        assert q.wait_idle()
        assert store.load(b["id"])["status"] == "cancelled"
        assert store.load(b["id"])["months"][0]["status"] == "waiting"
        assert store.load(a["id"])["status"] == "done"
    finally:
        q.stop()


def test_cancel_finished_job_is_an_error(env):
    store, build = env
    fake, runner = build()
    job = runner.run_job(new_job(store)["id"])
    with pytest.raises(JobError):
        JobQueue(runner).cancel(job["id"])


def test_restart_marks_running_jobs_interrupted_and_resume_redoes_only_unfinished(env):
    store, build = env
    fake, runner = build(fail_composite={("36RVV", 2024, 3)})
    job = runner.run_job(new_job(store)["id"])           # months 1, 2 done; 3 failed
    # simulate a crash in the middle of a later run: job running, month 3 mid-flight
    j = store.load(job["id"])
    j["status"], j["months"][2]["status"] = "running", "running"
    store.save(j)

    fake2, runner2 = build(cached=fake.cached)           # new server process; composites persist on disk
    q = JobQueue(runner2)
    assert store.mark_interrupted() == [job["id"]]
    j = store.load(job["id"])
    assert j["status"] == "interrupted" and j["months"][2]["status"] == "waiting"
    assert "interrupted" in store.read_log(job["id"])[0]

    q.start()
    try:
        q.resume(job["id"])
        assert q.wait_idle()
    finally:
        q.stop()
    j = store.load(job["id"])
    assert j["status"] == "done" and [m["status"] for m in j["months"]] == ["done"] * 3
    assert fake2.months_run("mosaic") == [(2024, 3)]                # months 1 and 2 untouched
    assert [c for c in fake2.calls if c[0] == "composite"] == [("composite", "36RVV", 2024, 3)]  # 36RUV reused


def test_queue_start_marks_running_interrupted_and_requeues_queued(env):
    store, build = env
    fake, runner = build()
    a = new_job(store, name="a")
    b = new_job(store, name="b")
    ja = store.load(a["id"]); ja["status"] = "running"; store.save(ja)
    q = JobQueue(runner)
    q.start()
    try:
        assert q.wait_idle()
    finally:
        q.stop()
    assert store.load(a["id"])["status"] == "interrupted"
    assert store.load(b["id"])["status"] == "done"


def test_resume_of_running_job_is_refused(env):
    store, build = env
    fake, runner = build()
    j = new_job(store)
    with pytest.raises(JobError):
        JobQueue(runner).resume(j["id"])           # still queued


def test_unknown_and_unsafe_job_ids_are_rejected(env):
    store, _ = env
    with pytest.raises(JobError):
        store.load("nope")
    with pytest.raises(JobError):
        store.folder(("../escape")).local_path()


def test_read_log_tails_from_offset(env):
    store, build = env
    job = new_job(store)
    store.append_log(job["id"], "one")
    text, off = store.read_log(job["id"])
    store.append_log(job["id"], "two")
    more, off2 = store.read_log(job["id"], off)
    assert "one" in text and "two" in more and "one" not in more and off2 > off


# ---- the real subprocess executor ------------------------------------------------------------

def test_subprocess_executor_streams_output_and_returns_exit_code(tmp_path):
    log = tmp_path / "x.log"
    rc = subprocess_executor([sys.executable, "-c", "print('hello'); import sys; sys.exit(3)"], log,
                             threading.Event())
    assert rc == 3 and "hello" in log.read_text()


def test_subprocess_executor_cancel_kills_the_process(tmp_path):
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    t0 = time.monotonic()
    rc = subprocess_executor([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log", cancel)
    assert time.monotonic() - t0 < 10 and rc != 0


# ---- phase 3: month statuses, log prefixes, restart handling -----------------------------------

def test_month_is_downloading_then_classifying_and_never_running(env):
    store, build = env
    fake, runner = build()
    seen = []
    inner = fake.__call__

    def spy(argv, log_path, cancel):
        job = store.load(job_id)
        seen.append((argv[3], job["months"][0]["status"]))
        return inner(argv, log_path, cancel)

    runner.executor = spy
    job_id = new_job(store, make_plan(months=((2024, 1),)))["id"]
    runner.run_job(job_id)
    assert seen == [("composite", "downloading"), ("composite", "downloading"), ("mosaic", "classifying")]
    assert store.load(job_id)["months"][0]["status"] == "done"


def test_prefix_passed_only_to_executors_that_take_it(env):
    store, build = env
    fake, runner = build()
    got = []

    def with_prefix(argv, log_path, cancel, prefix=None):
        got.append(prefix)
        return fake(argv, log_path, cancel)

    runner.executor = with_prefix
    runner.run_job(new_job(store, make_plan(months=((2024, 1),), tiles=("36RUV",)))["id"])
    assert got == ["dl 2024-01", "cls 2024-01"]
    runner.executor = fake                      # three-argument executor keeps working
    assert runner.run_job(new_job(store, make_plan(months=((2024, 2),)))["id"])["status"] == "done"


def test_subprocess_executor_prefixes_streamed_lines(tmp_path):
    log = tmp_path / "x.log"
    subprocess_executor([sys.executable, "-c", "print('a'); print('b')"], log, threading.Event(), prefix="dl 2024-02")
    assert log.read_text().splitlines() == ["dl 2024-02 a", "dl 2024-02 b"]


def test_restart_resets_all_in_flight_month_statuses(env):
    store, build = env
    job = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3), (2024, 4))))
    j = store.load(job["id"])
    j["status"] = "running"
    for m, s in zip(j["months"], ("downloading", "ready", "classifying", "running")):
        m["status"] = s
    store.save(j)
    assert store.mark_interrupted() == [job["id"]]
    assert [(m["status"], m["reason"]) for m in store.load(job["id"])["months"]] == [("waiting", "interrupted")] * 4


# -- overlapped lanes ------------------------------------------------------------------------------
class Gate:
    """Executor wrapper: mosaic of chosen months blocks until released; records start/end order."""

    def __init__(self, fake, hold_mosaic=()):
        self.fake, self.hold = fake, {k: threading.Event() for k in hold_mosaic}
        self.events, self.started = [], {}
        self.lock = threading.Lock()

    def __call__(self, argv, log_path, cancel, prefix=None):
        args = argv[3:]
        if args[0] == "composite":
            key = ("composite", int(args[args.index("--months") + 1]))
        else:
            key = ("mosaic", int(args[args.index("--from") + 1].split("-")[1]))
        with self.lock:
            self.events.append(("start",) + key)
        self.started.setdefault(key, threading.Event()).set()
        ev = self.hold.get(key[1]) if key[0] == "mosaic" else None
        if ev is not None:
            while not ev.is_set():
                if cancel.is_set():
                    return -15
                time.sleep(0.01)
        rc = self.fake(argv, log_path, cancel)
        with self.lock:
            self.events.append(("end",) + key)
        return rc

    def wait_started(self, kind, month, timeout=5):
        return self.started.setdefault((kind, month), threading.Event()).wait(timeout)


def _run_async(runner, job_id):
    t = threading.Thread(target=runner.run_job, args=(job_id,))
    t.start()
    return t


def test_next_month_downloads_while_previous_month_classifies(env):
    store, build = env
    fake, runner = build()
    gate = Gate(fake, hold_mosaic=(1,))
    runner.executor = gate
    job_id = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate.wait_started("mosaic", 1)
    assert gate.wait_started("composite", 2)             # month 2 downloads during classify of month 1
    time.sleep(0.2)
    assert ("end", "mosaic", 1) not in gate.events
    gate.hold[1].set()
    t.join(5)
    job = store.load(job_id)
    assert [m["status"] for m in job["months"]] == ["done"] * 3


def test_lookahead_is_one_month_and_at_most_one_ready(env):
    store, build = env
    fake, runner = build()
    gate = Gate(fake, hold_mosaic=(1, 2))
    runner.executor = gate
    job_id = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate.wait_started("composite", 2)
    time.sleep(0.3)                                       # month 1 still classifying
    assert ("start", "composite", 3) not in gate.events   # month 2 ready but not yet classifying
    assert [m["status"] for m in store.load(job_id)["months"]].count("ready") == 1
    gate.hold[1].set()
    assert gate.wait_started("mosaic", 2)
    assert gate.wait_started("composite", 3)
    gate.hold[2].set()
    t.join(5)
    assert [m["status"] for m in store.load(job_id)["months"]] == ["done"] * 3


def test_download_failure_does_not_interrupt_classification_and_producer_moves_on(env):
    store, build = env
    fake, runner = build(fail_composite={("36RUV", 2024, 2)})
    gate = Gate(fake, hold_mosaic=(1,))
    runner.executor = gate
    job_id = new_job(store, make_plan(tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate.wait_started("composite", 3)              # moved past failed month 2 during classify of 1
    assert store.load(job_id)["months"][1]["status"] == "failed"
    assert ("end", "mosaic", 1) not in gate.events
    gate.hold[1].set()
    t.join(5)
    job = store.load(job_id)
    assert [m["status"] for m in job["months"]] == ["done", "failed", "done"]
    assert job["months"][1]["reason"] == "composite for tile 36RUV failed (exit code 1)"
    assert job["status"] == "failed"


def test_classify_failure_keeps_composites_and_consumer_continues(env):
    store, build = env
    fake, runner = build(fail_mosaic={(2024, 2)})
    job_id = new_job(store)["id"]
    runner.run_job(job_id)
    job = store.load(job_id)
    assert [m["status"] for m in job["months"]] == ["done", "failed", "done"]
    assert job["months"][1]["reason"] == "mosaic/classify failed (exit code 1)"
    assert {d[1:] for d in fake.deleted} == {(2024, 1), (2024, 3)}


def test_unexpected_error_in_either_lane_fails_only_that_month(env):
    store, build = env
    fake, runner = build()
    inner = fake.__call__

    def boom(argv, log_path, cancel):
        args = argv[3:]
        if args[0] == "composite" and args[args.index("--months") + 1] == "2":
            raise RuntimeError("download blew up")
        if args[0] == "mosaic" and args[args.index("--from") + 1] == "2024-03":
            raise RuntimeError("classify blew up")
        return inner(argv, log_path, cancel)

    runner.executor = boom
    job_id = new_job(store)["id"]
    runner.run_job(job_id)
    job = store.load(job_id)
    assert [m["status"] for m in job["months"]] == ["done", "failed", "failed"]
    assert job["months"][1]["reason"] == "unexpected error: download blew up"
    assert job["months"][2]["reason"] == "unexpected error: classify blew up"
    assert job["status"] == "failed"


def test_cancel_during_overlap_resets_both_months_and_keeps_composites(env):
    store, build = env
    fake, runner = build()
    gate = Gate(fake, hold_mosaic=(1,))
    runner.executor = gate
    job_id = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate.wait_started("composite", 2)
    time.sleep(0.2)
    runner.cancel_event.set()
    t.join(5)
    assert not t.is_alive()
    job = store.load(job_id)
    assert job["status"] == "cancelled"
    assert [(m["status"], m["reason"]) for m in job["months"]] == [
        ("waiting", "cancelled"), ("waiting", "cancelled"), ("waiting", None)]
    assert fake.deleted == []
    assert ("36RUV", 2024, 2) in fake.cached
    # resume reuses the built composite
    runner.executor = fake
    runner.run_job(job_id)
    assert [m["status"] for m in store.load(job_id)["months"]] == ["done"] * 3
    assert fake.months_run("composite").count((2024, 2)) == 1


def test_cancel_stops_both_blocked_executors_and_nothing_is_written_afterwards(env):
    store, build = env
    fake, runner = build()
    saw_cancel = {}
    inner = Gate(fake, hold_mosaic=(1,))

    def ex(argv, log_path, cancel, prefix=None):
        args = argv[3:]
        if args[0] == "composite" and args[args.index("--months") + 1] == "2":   # download blocks until cancelled
            inner.events.append(("start", "composite", 2))
            while not cancel.wait(0.01):
                pass
            saw_cancel["dl"] = True
            return -15
        rc = inner(argv, log_path, cancel, prefix)
        if args[0] == "mosaic" and cancel.is_set():
            saw_cancel["cls"] = True
        return rc

    runner.executor = ex
    job_id = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate_started(inner, "mosaic", 1) and wait_for(lambda: ("start", "composite", 2) in inner.events)
    runner.cancel_event.set()
    t.join(5)
    assert not t.is_alive()
    assert saw_cancel == {"dl": True, "cls": True}
    job = store.load(job_id)
    assert job["status"] == "cancelled"
    assert [(m["status"], m["reason"]) for m in job["months"]] == [
        ("waiting", "cancelled"), ("waiting", "cancelled"), ("waiting", None)]
    assert fake.deleted == []
    before = (store.folder((job_id)).local_path() / "job.json").read_text()
    time.sleep(0.4)
    assert (store.folder((job_id)).local_path() / "job.json").read_text() == before     # no lane writes after cancelled
    assert not any(th.name == "job-download" and th.is_alive() for th in threading.enumerate())


def test_cancel_with_a_ready_month_resets_it_and_keeps_its_composites(env):
    store, build = env
    fake, runner = build()
    gate = Gate(fake, hold_mosaic=(1,))
    runner.executor = gate
    job_id = new_job(store, make_plan(months=((2024, 1), (2024, 2), (2024, 3)), tiles=("36RUV",)))["id"]
    t = _run_async(runner, job_id)
    assert gate.wait_started("composite", 2)
    assert wait_for(lambda: store.load(job_id)["months"][1]["status"] == "ready")
    runner.cancel_event.set()
    t.join(5)
    assert [(m["status"], m["reason"]) for m in store.load(job_id)["months"]][:2] == [
        ("waiting", "cancelled"), ("waiting", "cancelled")]
    assert ("36RUV", 2024, 2) in fake.cached and fake.deleted == []


def gate_started(gate, kind, month):
    return gate.wait_started(kind, month)


def wait_for(cond, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_cleanup_log_says_evicted_for_s3_composites(env):
    store, build = env
    fake, runner = build()
    runner._composite_delete = lambda tiles, y, m: [(Path("a.tif"), 2_000_000, "evicted")] * len(tiles)
    job = runner.run_job(new_job(store)["id"])
    log = (store.folder(job["id"]).local_path() / "job.log").read_text()
    assert "cleanup 2024-01: evicted 2 cached copy(ies) (S3 objects kept), freed 4 MB" in log


def test_month_with_a_no_scenes_tile_is_mosaicked_with_no_publish(env):
    store, build = env
    fake, runner = build(no_scenes={("36RVV", 2024, 2)})
    runner.run_job(new_job(store)["id"])
    flags = {int(a[a.index("--from") + 1][-2:]): "--no-publish" in a for a in fake.mosaic_args}
    assert flags == {1: False, 2: True, 3: False}


# -- reuse of finished months from the class map store ---------------------------------------------------

def seed_store(month, *, run="r1", refine=None, pct_fallback=2.0, pct_nodata=0.0, rasters=True):
    """Put a finished month for the test polygon into the class map store, as an earlier job would have."""
    from landcover import classmap_store
    from landcover.aoi import parse_aoi
    from landcover.classify_month import CLASSMAP_VERSION
    geom = parse_aoi(AOI).geometry
    entry = classmap_store.entry_ref(geom, run, refine, CLASSMAP_VERSION)
    stem = f"seed_2024{month:02d}"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        (src / f"{stem}_quality.tif").write_bytes(b"stored-quality")
        (src / f"{stem}_class.tif").write_bytes(b"stored-class")
        (src / f"{stem}.stats.json").write_text(json.dumps(
            {"pct_clean": 100 - pct_fallback - pct_nodata, "pct_fallback": pct_fallback, "pct_nodata": pct_nodata,
             "pixels_in_polygon": 777}))
        files = sorted(src.iterdir())
        if not rasters:
            files = [f for f in files if f.name.endswith(".stats.json")]
        classmap_store.publish(entry, geom, 2024, month, files)
    return entry


def results_of(store, job):
    return store.results_dir(job).local_path()


def test_month_in_the_store_is_reused_without_composites_or_mosaic(env):
    store, build = env
    fake, runner = build()
    entry = seed_store(2)
    job = runner.run_job(new_job(store)["id"])
    assert fake.months_run("mosaic") == [(2024, 1), (2024, 3)]
    assert {(c[2], c[3]) for c in fake.calls if c[0] == "composite"} == {(2024, 1), (2024, 3)}
    m = job["months"][1]
    assert (m["status"], m["reused"], m["reason"]) == ("done", True, "reused existing class map")
    assert m["stats"] == {"pct_clean": 98.0, "pct_fallback": 2.0, "pct_nodata": 0.0, "pixels_in_polygon": 777}
    assert m["attention"] is False
    assert m["outputs"] == {"quality": "field_202402_quality.tif", "class_map": "field_202402_class.tif"}
    out = results_of(store, job)
    assert (out / "field_202402_class.tif").read_bytes() == b"stored-class"
    assert (out / "field_202402.stats.json").exists()
    assert job["status"] == "done" and job["summary"]["done"] == 3
    assert not job["months"][0].get("reused")
    log = (store.folder(job["id"]).local_path() / "job.log").read_text()
    assert f"2024-02: reused class map from {entry.local_path()}" in log


def test_reused_month_does_not_run_composite_cleanup(env):
    store, build = env
    fake, runner = build()
    seed_store(2)
    runner.run_job(new_job(store)["id"])
    assert {(y, m) for _, y, m in fake.deleted} == {(2024, 1), (2024, 3)}


def test_month_flagged_for_attention_is_reused_and_keeps_its_flag(env):
    store, build = env
    fake, runner = build()
    seed_store(2, pct_fallback=25.0, pct_nodata=5.0)
    job = runner.run_job(new_job(store)["id"])
    m = job["months"][1]
    assert m["reused"] is True and m["status"] == "done" and m["attention"] is True
    assert job["summary"]["attention"] == 1


def test_months_without_an_entry_run_exactly_as_before(env):
    store, build = env
    fake, runner = build()
    seed_store(2)
    job = runner.run_job(new_job(store)["id"])
    for i in (0, 2):
        m = job["months"][i]
        assert m["status"] == "done" and not m.get("reused") and m["reason"] is None
    assert all("--no-publish" not in a for a in fake.mosaic_args)


def test_a_different_model_does_not_hit(env):
    store, build = env
    fake, runner = build()
    seed_store(2, run="some-other-run")
    job = runner.run_job(new_job(store)["id"])
    assert fake.months_run("mosaic") == [(2024, 1), (2024, 2), (2024, 3)]
    assert not job["months"][1].get("reused")


def test_refined_jobs_look_up_the_refined_model_key(env):
    store, build = env
    fake, runner = build()
    seed_store(2, refine="ref1")
    plain = runner.run_job(new_job(store, name="plain")["id"])
    assert not plain["months"][1].get("reused")           # an unrefined job must not take a refined map
    job = store.create(AOI, make_plan(), name="fine", config="cfg.yaml", options={"refine": True},
                       model={"run": "r1", "config": "v2.yaml", "refine_run": "ref1", "builtup_config": "b.yaml"})
    done = runner.run_job(job["id"])
    assert done["months"][1]["reused"] is True


def test_jobs_without_a_model_never_reuse(env):
    store, build = env
    fake, runner = build()
    seed_store(2)
    job = store.create(AOI, make_plan(), name="field", config="cfg.yaml")
    runner.run_job(job["id"])
    assert fake.months_run("mosaic") == [(2024, 1), (2024, 2), (2024, 3)]


def test_damaged_store_entry_is_a_miss(env):
    store, build = env
    fake, runner = build()
    seed_store(2, rasters=False)                          # stats file without its rasters
    job = runner.run_job(new_job(store)["id"])
    assert fake.months_run("mosaic") == [(2024, 1), (2024, 2), (2024, 3)]
    assert job["months"][1]["status"] == "done" and not job["months"][1].get("reused")


def test_reuse_survives_deleting_the_job_that_produced_the_entry(env):
    store, build = env
    fake, runner = build()
    seed_store(2)
    first = runner.run_job(new_job(store, name="first")["id"])
    shutil.rmtree(store.folder(first["id"]).local_path())
    second = runner.run_job(new_job(store, name="second")["id"])
    assert second["months"][1]["reused"] is True
    assert (results_of(store, second) / "second_202402_class.tif").read_bytes() == b"stored-class"


def test_reuse_works_across_names_and_results_folders(env, tmp_path):
    store, build = env
    fake, runner = build()
    seed_store(2)
    out = tmp_path / "elsewhere"
    out.mkdir()
    job = runner.run_job(new_job(store, name="renamed", output_parent=out)["id"])
    assert job["months"][1]["reused"] is True
    assert (out / job["id"] / "renamed_202402_class.tif").exists()


def test_resume_leaves_reused_months_alone(env):
    store, build = env
    fake, runner = build(fail_mosaic={(2024, 3)})
    seed_store(2)
    job = runner.run_job(new_job(store)["id"])
    assert job["status"] == "failed"
    stamp = (results_of(store, job) / "field_202402_class.tif").stat().st_mtime_ns
    fake.fail_mosaic.clear()
    again = runner.run_job(job["id"])
    assert again["status"] == "done" and again["months"][1]["reused"] is True
    assert (results_of(store, again) / "field_202402_class.tif").stat().st_mtime_ns == stamp
    log = (store.folder(job["id"]).local_path() / "job.log").read_text()
    assert log.count("reused class map from") == 1


def test_job_record_after_reuse_is_saved_to_disk(env):
    store, build = env
    fake, runner = build()
    seed_store(1)
    runner.run_job(new_job(store)["id"])
    saved = store.load(store.list()[0]["id"])
    assert saved["months"][0]["reused"] is True and saved["months"][0]["status"] == "done"


def test_month_whose_stored_stats_are_unreadable_fails_untagged(env):
    store, build = env
    fake, runner = build()
    entry = seed_store(2)
    (entry / "202402.stats.json").write_text("not json")
    job = runner.run_job(new_job(store)["id"])
    m = job["months"][1]
    assert m["status"] == "failed" and not m.get("reused")
    assert [x["status"] for x in (job["months"][0], job["months"][2])] == ["done", "done"]
