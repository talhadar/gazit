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

EP = {"date_from": "2019-06-10", "date_to": "2020-08-02", "months_mode": "endpoints"}


def test_endpoint_job_has_exactly_two_months_and_stores_the_mode(api):
    r = api.post("/api/jobs", json=body(profile="work", **EP))
    assert r.status_code == 200, r.text
    job = r.json()
    wait_idle(api)
    j = api.svc.get().store.load(job["id"])
    assert j["months_mode"] == "endpoints"
    assert [(m["year"], m["month"]) for m in j["months"]] == [(2019, 6), (2020, 8)]
    assert j["status"] == "done"
    mosaics = [a for a in api.steps.calls if a[3] == "mosaic"]
    assert len(mosaics) == 2


def test_range_job_stores_range_mode(api):
    job = api.post("/api/jobs", json=body(profile="work")).json()
    wait_idle(api)
    j = api.svc.get().store.load(job["id"])
    assert j["months_mode"] == "range" and len(j["months"]) == 2


def test_jobs_route_refuses_unknown_mode_and_bad_endpoints(api):
    cases = [
        {"months_mode": "weekly"},
        {**EP, "date_from": "2020-06-02", "date_to": "2020-06-28"},     # same month
        {**EP, "date_from": "2020-06", "date_to": "2999-01"},           # future end
        {**EP, "date_from": "2999-01", "date_to": "2999-05"},           # future start
        {**EP, "date_from": "2020-06", "date_to": "2020-01"},           # to before from
    ]
    for extra in cases:
        r = api.post("/api/jobs", json=body(profile="work", **extra))
        assert r.status_code == 422, (extra, r.text)
    assert api.get("/api/jobs").json()["jobs"] == []


def test_confirmation_uses_the_endpoint_count(api, monkeypatch):
    wide = body(profile="work", date_from="2019-01", date_to="2020-12")
    ep = {**wide, "months_mode": "endpoints"}
    n_range = api.post("/api/plan", json=wide).json()["summary"]["to_build"]
    n_ep = api.post("/api/plan", json=ep).json()["summary"]["to_build"]
    assert n_ep < n_range
    monkeypatch.setattr(app_mod, "CONFIRM_ABOVE", n_ep)                   # endpoint count is not above it
    assert api.post("/api/jobs", json=wide).status_code == 409
    assert api.post("/api/jobs", json=ep).status_code == 200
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
