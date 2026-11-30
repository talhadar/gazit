"""Start-and-end-month jobs: route, stored mode, legacy default, resume. No network, no browser."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("rasterio")

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui.jobs import JobRunner, JobStore  # noqa: E402

from ui.tests.test_jobs import Fake, make_plan, new_job  # noqa: E402,F401
from ui.tests.test_phase7 import api, body, creds_file, runs, wait_idle  # noqa: E402,F401

EP = {"start": "2019-06-10", "end": "2020-08-02", "every_months": 12}


def test_yearly_job_has_only_the_sampled_months(api):
    r = api.post("/api/jobs", json=body(profile="work", **EP))
    assert r.status_code == 200, r.text
    job = r.json()
    wait_idle(api)
    j = api.svc.get().store.load(job["id"])
    assert [(m["year"], m["month"]) for m in j["months"]] == [(2019, 6), (2020, 6)]
    assert j["status"] == "done"
    assert len([a for a in api.steps.calls if a[3] == "mosaic"]) == 2


def test_monthly_job_still_covers_every_month(api):
    job = api.post("/api/jobs", json=body(profile="work")).json()
    wait_idle(api)
    j = api.svc.get().store.load(job["id"])
    assert len(j["months"]) == 2


def test_jobs_route_refuses_bad_cadence_and_empty_plans(api):
    cases = [
        {"every_months": 3},
        {**EP, "start": "2999-01", "end": "2999-05", "every_months": 1},           # all future
        {**EP, "start": "2020-06", "end": "2020-01", "every_months": 1},           # end before first sample
    ]
    for extra in cases:
        r = api.post("/api/jobs", json=body(profile="work", **extra))
        assert r.status_code == 422, (extra, r.text)
    assert api.get("/api/jobs").json()["jobs"] == []


def test_confirmation_uses_the_cadence_count(api, monkeypatch):
    wide = body(profile="work", start="2019-01", end="2020-12", every_months=1)
    yearly = {**wide, "every_months": 12}
    n_all = api.post("/api/plan", json=wide).json()["summary"]["to_build"]
    n_yearly = api.post("/api/plan", json=yearly).json()["summary"]["to_build"]
    assert n_yearly < n_all
    monkeypatch.setattr(app_mod, "CONFIRM_ABOVE", n_yearly)
    assert api.post("/api/jobs", json=wide).status_code == 409
    assert api.post("/api/jobs", json=yearly).status_code == 200
    wait_idle(api)


def test_job_without_mode_loads_and_lists_as_range(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = new_job(store)
    path = store.folder((job["id"])).local_path() / "job.json"
    data = json.loads(path.read_text())
    data.pop("months_mode")
    path.write_text(json.dumps(data))
    assert store.load(job["id"])["months_mode"] == "range"
    assert store.list()[0]["months_mode"] == "range"


def test_resume_of_endpoint_job_reruns_only_the_failed_month(tmp_path):
    store = JobStore(tmp_path / "jobs")
    plan = make_plan(months=((2023, 6), (2025, 6)))
    plan["months_mode"] = "endpoints"
    fake = Fake(store.local_root, fail_composite={("36RVV", 2025, 6)})
    fake.deleted = []
    runner = JobRunner(store, executor=fake, composite_exists=fake.exists, composite_delete=fake.delete)
    job = runner.run_job(new_job(store, plan=plan)["id"])
    assert store.load(job["id"])["months_mode"] == "endpoints"
    assert [m["status"] for m in store.load(job["id"])["months"]][0] == "done"
    fake.fail_composite = set()
    fake.calls.clear()
    runner.run_job(job["id"])
    assert fake.months_run("mosaic") == [(2025, 6)]
    assert [m["status"] for m in store.load(job["id"])["months"]] == ["done", "done"]
