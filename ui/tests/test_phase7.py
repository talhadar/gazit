"""Models, credential profiles and jobs through the API. Fake steps and a fake credential checker: no network."""
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import access  # noqa: E402
from landcover_ui import app as app_mod  # noqa: E402
from landcover.paths import local_dir  # noqa: E402
from landcover_ui.models import list_models  # noqa: E402
from tests.conftest import make_run  # noqa: E402

RECT = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
    [35.20, 32.55], [35.30, 32.55], [35.30, 32.65], [35.20, 32.65], [35.20, 32.55]]]}}
SECRET = "s3cr3t-value-never-shown"


def write_run(name, kind, created, parent=None, macro_f1=0.8, acc=0.9):
    m = {"kind": kind, "created": created, "classes": {"0": "water", "1": "other"}, "year": 2021}
    if parent:
        m.update(parent_run=parent, output_codes={"building": 4, "other_human_made": 5})
    make_run(name, m, {"cv_metrics.json": json.dumps({"mean_accuracy": acc, "mean_macro_f1": macro_f1})})


@pytest.fixture()
def runs(tmp_path):
    write_run("v2_old", "single_image", "2026-01-01T00:00:00+00:00")
    write_run("v2_new", "single_image", "2026-05-01T00:00:00+00:00")
    write_run("v2b_a", "builtup_stage2", "2026-05-02T00:00:00+00:00", parent="v2_new", macro_f1=0.745, acc=0.747)
    return local_dir("runs")


@pytest.fixture()
def creds_file(tmp_path, monkeypatch):
    f = tmp_path / "credentials"
    f.write_text(f"[work]\naws_access_key_id = AKIA123\naws_secret_access_key = {SECRET}\n\n[other]\n"
                 f"aws_access_key_id = AKIA999\naws_secret_access_key = {SECRET}\n\n[notes]\nfoo = bar\n")
    monkeypatch.setenv("CDSE_CREDENTIALS_FILE", str(f))
    monkeypatch.delenv("CDSE_S3_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CDSE_S3_SECRET_KEY", raising=False)
    monkeypatch.delenv("CDSE_PROFILE", raising=False)
    return f


class FakeSteps:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, log_path, cancel):
        self.calls.append(argv)
        with open(log_path, "ab") as fh:
            fh.write(b"fake step\n")
        args = argv[3:]
        if args[0] == "composite":
            from landcover.paths import composite_path
            opt = {a: args[i + 1] for i, a in enumerate(args) if a.startswith("--") and i + 1 < len(args)}
            tile = opt["--tiles"]
            composite_path(tile, int(opt["--year"]), int(opt["--months"])).write_text("x")
        if args[0] == "mosaic":
            opt = {a: args[i + 1] for i, a in enumerate(args) if a.startswith("--") and i + 1 < len(args)}
            from pathlib import Path
            out = Path(opt["--out-dir"])
            stem = f"{opt['--name']}_{opt['--from'].replace('-', '')}"
            (out / f"{stem}.stats.json").write_text(json.dumps(
                {"pct_clean": 70, "pct_fallback": 25, "pct_nodata": 5, "pixels_in_polygon": 10}))
            (out / f"{stem}.tif").write_bytes(b"x")
            (out / f"{stem}_class.tif").write_bytes(b"x")
            if "--urban-greenery" in args:
                (out / f"{stem}_urban_class.tif").write_bytes(b"x")
        return 0


@pytest.fixture()
def api(tmp_path, monkeypatch, runs, creds_file):
    steps = FakeSteps()
    state = {"ok": True, "message": "OK: fake"}
    svc = app_mod.Services(executor=steps, checker=lambda p: dict(state))
    with TestClient(app_mod.create_app(svc)) as c:
        c.steps, c.cred_state, c.svc = steps, state, svc
        yield c


def body(**kw):
    b = {"aoi": RECT, "start": "2020-03", "end": "2020-04", "every_months": 1, "name": "field"}
    b.update(kw)
    return b


def wait_idle(c):
    assert c.svc.queue.wait_idle(15)


def test_models_newest_first(api):
    ids = [m["id"] for m in api.get("/api/models").json()["models"]]
    assert ids == ["v2_new", "v2_old"]


def test_refinement_only_for_matching_parent_and_labelled_experimental(api):
    ms = {m["id"]: m for m in api.get("/api/models").json()["models"]}
    assert ms["v2_old"]["refinement"] is None
    ref = ms["v2_new"]["refinement"]
    assert ref["id"] == "v2b_a" and ref["experimental"] is True
    assert ref["macro_f1"] == 0.745 and ref["accuracy"] == 0.747 and ref["passed_gate"] is False
    assert ref["output_codes"] == {"building": 4, "other_human_made": 5}


def test_unreadable_manifests_are_ignored(runs):
    (runs / "junk").mkdir()
    (runs / "junk" / "manifest.json").write_text("{nope")
    assert [m["id"] for m in list_models()] == ["v2_new", "v2_old"]


def test_old_path_based_runs_are_not_offered(runs):
    (runs / "legacy").mkdir()
    (runs / "legacy" / "manifest.json").write_text(json.dumps({"kind": "single_image", "created": "2027-01-01"}))
    assert "legacy" not in [m["id"] for m in list_models()]


def test_profiles_list_names_only(api):
    r = api.get("/api/profiles")
    assert r.json()["profiles"] == ["work", "other"]
    assert SECRET not in r.text and "AKIA" not in r.text


def test_credential_check_ok_and_error_without_leaking(api):
    r = api.post("/api/credentials/check", json={"profile": "work"})
    assert r.json()["ok"] is True
    api.cred_state.update(ok=False, message="storage request failed: 403")
    r = api.post("/api/credentials/check", json={"profile": "work"})
    assert r.json() == {"ok": False, "message": "storage request failed: 403", "profile": "work"}
    assert api.post("/api/credentials/check", json={"profile": "nope"}).status_code == 422


def test_real_check_reports_missing_credentials_without_secrets(tmp_path, monkeypatch, creds_file):
    monkeypatch.setenv("CDSE_CREDENTIALS_FILE", str(tmp_path / "absent"))
    monkeypatch.delenv("CDSE_S3_ACCESS_KEY", raising=False)     # a developer's .env must not leak into this test
    monkeypatch.delenv("CDSE_S3_SECRET_KEY", raising=False)
    monkeypatch.delenv("CDSE_PROFILE", raising=False)
    monkeypatch.chdir(tmp_path)
    res = access.check_credentials("work")
    assert res["ok"] is False and "work" in res["message"]
    res = access.check_credentials(None)
    assert res["ok"] is False and SECRET not in res["message"]


def test_start_queues_runs_and_streams_log(api):
    r = api.post("/api/jobs", json=body(profile="work"))
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] in ("queued", "running", "done")
    wait_idle(api)
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done" and [m["status"] for m in done["months"]] == ["done", "done"]
    log = api.get(f"/api/jobs/{job['id']}/log").json()
    assert "fake step" in log["text"]
    tail = api.get(f"/api/jobs/{job['id']}/log", params={"offset": log["offset"]}).json()
    assert tail["text"] == "" and tail["offset"] == log["offset"]
    assert job["id"] in [j["id"] for j in api.get("/api/jobs").json()["jobs"]]
    assert "plan" not in done


def _mosaic_argv(api):
    return " ".join(map(str, next(c for c in api.steps.calls if c[3] == "mosaic")))


def test_job_pins_newest_model_and_refines_with_its_child_run(api):
    r = api.post("/api/jobs", json=body(profile="work", refine=False))
    assert r.status_code == 200, r.text
    wait_idle(api)
    argv = _mosaic_argv(api)
    assert "--model-run v2_new" in argv and "--refine-run v2b_a" in argv
    job = api.svc.store.load(r.json()["id"])
    assert job["model"]["id"] == "v2_new" and job["model"]["refine_id"] == "v2b_a"
    assert job["options"]["refine"] is True
    assert any("--profile" in a and "work" in a for a in map(lambda c: " ".join(map(str, c)), api.steps.calls))


def test_submitted_refine_is_ignored_and_a_missing_model_means_the_newest(api):
    for kw in ({}, {"refine": True}, {"refine": False}, {"model": None}):
        r = api.post("/api/jobs", json=body(profile="work", **kw))
        assert r.status_code == 200, (kw, r.text)
        assert api.svc.store.load(r.json()["id"])["model"]["id"] == "v2_new"


def test_an_unknown_model_is_422_and_an_offered_older_one_can_be_picked(api):
    for bad in ("ghost", "/etc", 5):
        assert api.post("/api/jobs", json=body(profile="work", model=bad)).status_code == 422
        assert api.post("/api/plan", json=body(model=bad)).status_code == 422
    r = api.post("/api/jobs", json=body(profile="work", model="v2_old"))
    assert r.status_code == 200, r.text
    assert api.svc.store.load(r.json()["id"])["model"]["id"] == "v2_old"


def test_newest_model_without_refinement_runs_unrefined_even_if_older_has_one(api, runs):
    write_run("v2_newest", "single_image", "2026-06-01T00:00:00+00:00")
    r = api.post("/api/jobs", json=body(profile="work", refine=True))
    assert r.status_code == 200
    job = api.svc.store.load(r.json()["id"])
    assert job["model"]["id"] == "v2_newest" and "refine_run" not in job["model"]
    assert job["options"]["refine"] is False
    wait_idle(api)
    argv = _mosaic_argv(api)
    assert "--model-run v2_newest" in argv and "--refine-run" not in argv


def test_job_without_any_model_is_422(api, runs):
    import shutil
    for d in runs.iterdir():
        shutil.rmtree(d)
    r = api.post("/api/jobs", json=body())
    assert r.status_code == 422 and r.json()["detail"] == "No trained model found"
    assert api.svc.store.list() == []


def test_resume_keeps_the_pinned_model_after_a_newer_one_is_trained(api):
    r = api.post("/api/jobs", json=body(profile="work"))
    wait_idle(api)
    job_id = r.json()["id"]
    write_run("v2_later", "single_image", "2026-09-01T00:00:00+00:00")
    api.steps.calls.clear()
    job = api.svc.store.load(job_id)
    job["months"][0]["status"] = "failed"
    job["status"] = "failed"
    api.svc.store.save(job)
    assert api.post(f"/api/jobs/{job_id}/resume").status_code == 200
    wait_idle(api)
    argv = _mosaic_argv(api)
    assert "--model-run v2_new" in argv and "v2_later" not in argv and "--refine-run v2b_a" in argv
    assert api.svc.store.load(job_id)["model"]["id"] == "v2_new"


def test_latest_model_endpoint_states(api, runs):
    m = api.get("/api/models/latest").json()["model"]
    assert m["id"] == "v2_new" and m["accuracy"] == 0.9
    assert m["refinement"]["id"] == "v2b_a" and m["refinement"]["experimental"] is True
    write_run("v2_newest", "single_image", "2026-06-01T00:00:00+00:00")
    m = api.get("/api/models/latest").json()["model"]
    assert m["id"] == "v2_newest" and m["refinement"] is None
    import shutil
    for d in runs.iterdir():
        shutil.rmtree(d)
    assert api.get("/api/models/latest").json() == {"model": None}


def test_bad_inputs_rejected(api):
    assert api.post("/api/jobs", json=body(profile="ghost")).status_code == 422
    assert api.post("/api/jobs", json=body(start="2020-05", end="2020-03", every_months=1)).status_code == 422
    assert api.post("/api/jobs", json=body(start="2099-01", end="2099-02", every_months=1)).status_code == 422
    assert api.svc.store.list() == []


def test_failed_credential_check_blocks_start(api):
    api.cred_state.update(ok=False, message="storage request failed: 403")
    r = api.post("/api/jobs", json=body(profile="work"))
    assert r.status_code == 422 and "403" in r.json()["detail"]
    assert api.svc.store.list() == []


def test_large_plan_needs_confirmation(api):
    r = api.post("/api/jobs", json=body(start="2018-01", end="2019-12", every_months=1))
    assert r.status_code == 409
    assert api.svc.store.list() == []


def test_attention_flag_for_unclean_months(api):
    job = api.post("/api/jobs", json=body()).json()
    wait_idle(api)
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert all(m["attention"] for m in done["months"]) and done["summary"]["attention"] == 2


def test_cancel_and_resume_from_api(api, monkeypatch):
    import threading
    gate = threading.Event()
    real = api.steps.__call__

    def slow(argv, log_path, cancel):
        while not cancel.is_set() and not gate.is_set():
            time.sleep(0.01)
        return -15 if cancel.is_set() else real(argv, log_path, cancel)

    api.svc.runner.executor = slow
    job = api.post("/api/jobs", json=body()).json()
    for _ in range(300):
        if api.get(f"/api/jobs/{job['id']}").json()["status"] == "running":
            break
        time.sleep(0.01)
    assert api.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    wait_idle(api)
    assert api.get(f"/api/jobs/{job['id']}").json()["status"] == "cancelled"
    assert api.post(f"/api/jobs/{job['id']}/cancel").status_code == 409     # nothing left to cancel
    api.svc.runner.executor = real
    assert api.post(f"/api/jobs/{job['id']}/resume").status_code == 200
    wait_idle(api)
    assert api.get(f"/api/jobs/{job['id']}").json()["status"] == "done"


def test_jobs_survive_a_restart_and_show_interrupted(tmp_path, monkeypatch, runs, creds_file):
    steps = FakeSteps()
    first = app_mod.Services(executor=steps, checker=lambda p: {"ok": True, "message": "OK"})
    with TestClient(app_mod.create_app(first)) as c:
        job = c.post("/api/jobs", json=body()).json()
        first.queue.wait_idle(15)
    store = first.store
    j = store.load(job["id"])                      # simulate a crash mid-run
    j["status"] = "running"
    j["months"][1]["status"] = "running"
    store.save(j)
    second = app_mod.Services(executor=steps, checker=lambda p: {"ok": True, "message": "OK"})
    with TestClient(app_mod.create_app(second)) as c:      # "reopened page" against a restarted server
        listed = {x["id"]: x for x in c.get("/api/jobs").json()["jobs"]}
        assert listed[job["id"]]["status"] == "interrupted"
        assert "interrupted" in c.get(f"/api/jobs/{job['id']}/log").json()["text"]
        assert c.post(f"/api/jobs/{job['id']}/resume").status_code == 200
        second.queue.wait_idle(15)
        assert c.get(f"/api/jobs/{job['id']}").json()["status"] == "done"


def test_unknown_or_unsafe_job_id_is_404(api):
    assert api.get("/api/jobs/nope").status_code == 404
    assert api.get("/api/jobs/..%2Fetc/log").status_code == 404
