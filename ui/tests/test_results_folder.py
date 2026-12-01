"""Phase 1 of 'choose results folder': validation, store, runner and the routes that read results."""
import json
import os
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("rasterio")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui.jobs import JobError, JobRunner, JobStore, validate_output_parent  # noqa: E402

from ui.tests.test_jobs import AOI, Fake, make_plan, new_job  # noqa: E402,F401
from ui.tests.test_phase8 import write_class, write_image  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "jobs")


# ---------------------------------------------------------------- validation
def test_relative_path_is_rejected(tmp_path):
    with pytest.raises(JobError, match="absolute"):
        validate_output_parent("results/here")


def test_missing_parent_is_rejected_and_nothing_is_created(tmp_path):
    target = tmp_path / "nope" / "deeper"
    with pytest.raises(JobError, match="parent folder does not exist"):
        validate_output_parent(str(target))
    assert not (tmp_path / "nope").exists()


def test_folder_whose_parent_exists_is_created(tmp_path):
    p = validate_output_parent(str(tmp_path / "client_a"))
    assert p.local_path().is_dir() and p.local_path() == (tmp_path / "client_a").resolve()


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX permissions and a non-root user")
def test_folder_that_cannot_be_written_is_rejected(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        with pytest.raises(JobError, match="cannot write"):
            validate_output_parent(str(ro))
    finally:
        ro.chmod(0o700)


def test_a_file_is_not_a_folder(tmp_path):
    f = tmp_path / "f.txt"
    f.write_text("x")
    with pytest.raises(JobError, match="not a folder"):
        validate_output_parent(str(f))


def test_failed_validation_creates_no_job_folder(store, tmp_path):
    with pytest.raises(JobError):
        new_job(store, output_parent="relative/path")
    assert list(store.local_root.iterdir()) == []


# ---------------------------------------------------------------- store and runner
def test_default_job_results_dir_is_its_own_folder(store):
    job = new_job(store)
    assert job["output_dir"] == str(store.folder((job["id"])).local_path().resolve())
    assert store.results_dir(job).local_path() == store.folder((job["id"])).local_path().resolve()


def test_custom_job_gets_subfolder_with_aoi_copy_and_keeps_records_home(store, tmp_path):
    parent = tmp_path / "elsewhere"
    parent.mkdir()
    job = new_job(store, output_parent=str(parent))
    out = parent.resolve() / job["id"]
    assert job["output_dir"] == str(out) and store.results_dir(job).local_path() == out
    assert json.loads((out / "aoi.geojson").read_text()) == AOI
    home = store.folder((job["id"])).local_path()
    assert (home / "job.json").exists() and (home / "job.log").exists() and (home / "aoi.geojson").exists()


def test_runner_passes_results_folder_and_writes_outputs_there(store, tmp_path):
    parent = tmp_path / "elsewhere"
    parent.mkdir()
    fake = Fake(store.local_root)
    runner = JobRunner(store, executor=fake, composite_exists=fake.exists)
    job = new_job(store, output_parent=str(parent))
    done = runner.run_job(job["id"])
    out = parent.resolve() / job["id"]
    assert done["status"] == "done"
    assert set(fake.out_dirs) == {str(out)}
    assert (out / "field_202401_class.tif").exists() and (out / "field_202401.stats.json").exists()
    home = store.folder((job["id"])).local_path()
    assert not list(home.glob("*.tif")) and not list(home.glob("*.stats.json"))
    assert done["months"][0]["stats"]["pct_clean"] == 98.0


def test_legacy_job_without_output_dir_uses_its_own_folder(store):
    fake = Fake(store.local_root)
    runner = JobRunner(store, executor=fake, composite_exists=fake.exists)
    job = new_job(store)
    del job["output_dir"]
    store.save(job)
    runner.run_job(job["id"])
    assert store.results_dir(store.load(job["id"])).local_path() == store.folder((job["id"])).local_path()
    assert set(fake.out_dirs) == {str(store.folder((job["id"])).local_path())}
    assert (store.folder((job["id"])).local_path() / "field_202401_class.tif").exists()


# ---------------------------------------------------------------- routes read the results folder
@pytest.fixture
def api(tmp_path, monkeypatch):
    svc = app_mod.Services(executor=lambda *a: 0, checker=lambda p: {"ok": True, "message": "ok"})
    with TestClient(app_mod.create_app(svc)) as c:
        c.svc, c.tmp = svc, tmp_path
        yield c


def make_job(api, custom: bool, legacy=False):
    s = api.svc.get()
    parent = api.tmp / "ext"
    parent.mkdir(exist_ok=True)
    plan = {"projection": {"epsg": 32636}, "tiles": {"selected": [{"tile": "36SYC"}]},
            "months": [{"year": 2021, "month": 3}, {"year": 2021, "month": 4}]}
    j = s.store.create(AOI, plan, name="field", config="x.yaml",
                       model={"id": "m", "run": "r", "classes": {"0": "water", "1": "agri", "2": "human"}},
                       options={"refine": False}, output_parent=str(parent) if custom else None)
    if legacy:
        j.pop("output_dir")
    out = s.store.results_dir(j).local_path()
    for m in j["months"]:
        stem = f"field_{m['year']}{m['month']:02d}"
        write_class(out / f"{stem}_class.tif")
        write_image(out / f"{stem}.tif")
        m["status"] = "done"
        m["outputs"] = {"image": f"{stem}.tif", "class_map": f"{stem}_class.tif"}
    s.store.save(j)
    return j, out


@pytest.mark.parametrize("custom,legacy", [(True, False), (False, False), (False, True)])
def test_viewer_render_stats_inspect_compare_work_for_any_results_folder(api, custom, legacy):
    j, out = make_job(api, custom, legacy)
    jid = j["id"]
    v = api.get(f"/api/jobs/{jid}/viewer").json()
    assert [m["key"] for m in v["months"]] == ["202103", "202104"]
    r = api.get(f"/api/jobs/{jid}/render/202103/class.png")
    assert r.status_code == 200
    assert api.get(f"/api/jobs/{jid}/stats/202103").json()["total"] > 0
    lat, lng = v["months"][0]["bounds"][0][0] + 0.05, v["months"][0]["bounds"][0][1] + 0.05
    assert api.get(f"/api/jobs/{jid}/inspect/202103", params={"lat": lat, "lng": lng}).status_code == 200
    a, b = f"job:{jid}/202103", f"job:{jid}/202104"
    assert api.get("/api/compare", params={"a": a, "b": b}).status_code == 200
    assert api.get("/api/export/bar", params={"a": a, "b": b}).status_code == 200
    assert api.get("/api/export/excel", params={"a": a, "b": b}).status_code == 200
    # render and count caches live in the cache area, never in the results folder
    assert not any(out.rglob("*.png")) and not any(out.rglob("*.counts.json"))
    d = api.get(f"/api/jobs/{jid}").json()
    assert d["output_dir"] == str(out)


def test_custom_folder_render_cache_not_in_job_folder(api):
    j, out = make_job(api, True)
    api.get(f"/api/jobs/{j['id']}/render/202103/class.png")
    home = api.svc.get().store.folder((j["id"])).local_path()
    assert not list(home.rglob("*.png")) and not list(home.glob("*.tif"))


# ---------------------------------------------------------------- POST /api/jobs
from ui.tests.test_phase7 import api as jobs_api, body, creds_file, runs, wait_idle  # noqa: E402,F401


def test_create_with_relative_or_missing_parent_is_422_and_makes_no_job(jobs_api, tmp_path):
    for bad in ("relative/dir", str(tmp_path / "no" / "parent")):
        r = jobs_api.post("/api/jobs", json=body(profile="work", output_dir=bad))
        assert r.status_code == 422 and r.json()["detail"]
    assert jobs_api.get("/api/jobs").json()["jobs"] == []


def test_create_with_folder_writes_results_there_and_empty_means_default(jobs_api, tmp_path):
    dest = tmp_path / "client"
    r = jobs_api.post("/api/jobs", json=body(profile="work", output_dir=str(dest)))
    assert r.status_code == 200, r.text
    job = r.json()
    wait_idle(jobs_api)
    out = dest.resolve() / job["id"]
    assert job["output_dir"] == str(out)
    assert (out / "aoi.geojson").exists() and list(out.glob("*_class.tif"))
    home = jobs_api.svc.get().store.folder((job["id"])).local_path()
    assert (home / "job.json").exists() and not list(home.glob("*.tif"))
    d = jobs_api.post("/api/jobs", json=body(profile="work", output_dir="")).json()
    assert d["output_dir"] == str(jobs_api.svc.get().store.folder((d["id"])).local_path().resolve())


def test_server_settings_supply_results_folder_and_keep_composites_when_body_omits_them(jobs_api, tmp_path, monkeypatch):
    dest = tmp_path / "from-env"
    dest.mkdir()
    monkeypatch.setenv("LANDCOVER_RESULTS_DIR", str(dest))
    monkeypatch.setenv("LANDCOVER_KEEP_COMPOSITES", "1")
    job = jobs_api.post("/api/jobs", json=body(profile="work")).json()
    assert job["output_dir"] == str(dest.resolve() / job["id"]) and job["options"]["keep_composites"] is True
    wait_idle(jobs_api)
    # an explicit body value still wins
    other = jobs_api.post("/api/jobs", json=body(profile="work", output_dir="", keep_composites=False)).json()
    assert other["output_dir"] == str(jobs_api.svc.get().store.folder(other["id"]).local_path().resolve())
    assert other["options"]["keep_composites"] is False


# ---------------------------------------------------------------- phase 2: picker sees job results folders
def test_class_maps_in_a_custom_folder_are_listed_grouped_by_area(api):
    j, out = make_job(api, True)
    r = api.get("/api/class-maps").json()
    maps = [m for g in r["groups"] if g["area"] == "field" for m in g["maps"]]
    mine = [m for m in maps if m["root"] == "output"]
    assert sorted(m["month"] for m in mine) == ["2021-03", "2021-04"]
    assert {m["job"] for m in mine} == {j["id"]}
    assert str(out.resolve()) in r["roots"].values()


def test_path_routes_work_for_maps_in_a_custom_folder_with_job_legend(api):
    j, out = make_job(api, True)
    a, b = str(out / "field_202103_class.tif"), str(out / "field_202104_class.tif")
    v = api.get("/api/raster/viewer", params={"path": [a, b]}).json()
    assert [r["name"] for r in v["legend"]] == ["water", "agri"]
    assert api.get("/api/raster/render/class.png", params={"path": a}).status_code == 200
    assert api.get("/api/raster/stats", params={"path": a}).json()["total"] > 0
    lat, lng = v["months"][0]["bounds"][0][0] + 0.05, v["months"][0]["bounds"][0][1] + 0.05
    assert api.get("/api/raster/inspect", params={"path": a, "lat": lat, "lng": lng}).status_code == 200
    c = api.get("/api/compare", params={"a": a, "b": b})
    assert c.status_code == 200 and "class " not in json.dumps(c.json()["classes"])
    assert api.get("/api/export/bar", params={"a": a, "b": b}).status_code == 200
    assert api.get("/api/export/excel", params={"a": a, "b": b}).status_code == 200


def test_paths_outside_every_allowed_root_are_still_refused(api, tmp_path):
    make_job(api, True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    write_class(outside / "x_202103_class.tif")
    ext = tmp_path / "ext"
    for p in (outside / "x_202103_class.tif",
              ext / ".." / "elsewhere" / "x_202103_class.tif"):
        assert api.get("/api/raster/stats", params={"path": str(p)}).status_code == 403
    if hasattr(os, "symlink"):
        (ext / "link").symlink_to(outside, target_is_directory=True)
        r = api.get("/api/raster/stats", params={"path": str(ext / "link" / "x_202103_class.tif")})
        assert r.status_code == 403
    assert "elsewhere" not in json.dumps(api.get("/api/class-maps").json()["groups"])


# ---------------------------------------------------------------- phase 3: unavailable folders
def _vanishing_runner(store, parent, vanish_after_month):
    """Fake executor that deletes the results folder after the given mosaic has run."""
    import shutil
    fake = Fake(store.local_root)
    inner = fake.__call__

    def ex(argv, log_path, cancel):
        rc = inner(argv, log_path, cancel)
        if argv[3] == "mosaic" and fake.calls[-1][:3] == ("mosaic", 2024, vanish_after_month):
            shutil.rmtree(parent)
        return rc
    return fake, JobRunner(store, executor=ex, composite_exists=fake.exists)


def test_missing_results_folder_fails_remaining_months_then_resume_uses_same_folder(store, tmp_path):
    parent = tmp_path / "usb"
    parent.mkdir()
    job = new_job(store, output_parent=str(parent))
    out = job["output_dir"]
    fake, runner = _vanishing_runner(store, parent, 1)
    done = runner.run_job(job["id"])
    states = [m["status"] for m in done["months"]]
    assert states[0] == "done" and set(states[1:]) == {"failed"} and done["status"] == "failed"
    assert done["months"][1]["reason"] == f"output folder unavailable: {out}"
    assert [c for c in fake.calls if c[0] == "mosaic"] == [("mosaic", 2024, 1)]  # others never attempted

    parent.mkdir()
    (parent / job["id"]).mkdir()
    fake.calls.clear()
    resumed = JobRunner(store, executor=fake, composite_exists=fake.exists).run_job(job["id"])
    assert resumed["status"] == "done" and resumed["output_dir"] == out
    assert [c[1:] for c in fake.calls if c[0] == "mosaic"] == [(2024, 2), (2024, 3)]  # month 1 not redone
    assert set(fake.out_dirs[-2:]) == {out}


def test_composites_are_not_written_to_results_folder(store, tmp_path):
    parent = tmp_path / "ext"
    parent.mkdir()
    job = new_job(store, output_parent=str(parent))
    runner = JobRunner(store, executor=lambda *a: 0)
    argv = runner.composite_argv(store.load(job["id"]), "36RUV", 2024, 1)
    assert str(parent) not in " ".join(map(str, argv))


def test_job_responses_report_output_exists(api):
    import shutil
    j, out = make_job(api, True)
    assert api.get(f"/api/jobs/{j['id']}").json()["output_exists"] is True
    shutil.rmtree(out)
    assert api.get(f"/api/jobs/{j['id']}").json()["output_exists"] is False
    listed = {x["id"]: x for x in api.get("/api/jobs").json()["jobs"]}
    assert listed[j["id"]]["output_exists"] is False
