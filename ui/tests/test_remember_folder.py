"""Phase 4 of 'choose results folder': the last custom folder is remembered in data/ui_settings.json."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("rasterio")

from landcover_ui import settings  # noqa: E402

from ui.tests.test_phase7 import api as jobs_api, body, creds_file, runs, wait_idle  # noqa: E402,F401


def settings_file(api):
    return api.svc.get().store.local_root.parent / "ui_settings.json"


def test_settings_roundtrip_and_clear(tmp_path):
    f = tmp_path / "sub" / "ui_settings.json"
    assert settings.read_last_output_parent(f) is None
    settings.write_last_output_parent(f, "/some/where")
    assert settings.read_last_output_parent(f) == "/some/where"
    settings.write_last_output_parent(f, None)
    assert settings.read_last_output_parent(f) is None
    assert not list(f.parent.glob(".ui_settings-*"))


@pytest.mark.parametrize("junk", ["", "{not json", "[]", '{"last_output_parent": 5}', '{"last_output_parent": ""}'])
def test_corrupt_or_odd_file_is_no_preference(tmp_path, junk):
    f = tmp_path / "ui_settings.json"
    f.write_text(junk)
    assert settings.read_last_output_parent(f) is None


def test_unwritable_settings_location_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    settings.write_last_output_parent(blocker / "ui_settings.json", "/x")      # parent is a file


def test_first_use_returns_default_location_and_no_preference(jobs_api):
    s = jobs_api.get("/api/settings").json()
    assert s["last_output_parent"] is None
    assert s["default_output_parent"] == str(jobs_api.svc.get().store.local_root.resolve())


def test_custom_folder_is_remembered_and_default_clears_it(jobs_api, tmp_path):
    dest = tmp_path / "client"
    assert jobs_api.post("/api/jobs", json=body(profile="work", output_dir=str(dest))).status_code == 200
    assert jobs_api.get("/api/settings").json()["last_output_parent"] == str(dest.resolve())
    assert json.loads(settings_file(jobs_api).read_text())["last_output_parent"] == str(dest.resolve())
    assert jobs_api.post("/api/jobs", json=body(profile="work", output_dir=None)).status_code == 200
    assert jobs_api.get("/api/settings").json()["last_output_parent"] is None
    wait_idle(jobs_api)


def test_default_location_submitted_as_typed_is_a_default_job(jobs_api, tmp_path):
    jobs_api.post("/api/jobs", json=body(profile="work", output_dir=str(tmp_path / "client")))
    default = jobs_api.get("/api/settings").json()["default_output_parent"]
    j = jobs_api.post("/api/jobs", json=body(profile="work", output_dir=default)).json()
    assert j["output_dir"] == str(jobs_api.svc.get().store.folder((j["id"])).local_path().resolve())
    assert jobs_api.get("/api/settings").json()["last_output_parent"] is None
    wait_idle(jobs_api)


def test_failed_creation_keeps_previous_preference(jobs_api, tmp_path):
    good = tmp_path / "client"
    jobs_api.post("/api/jobs", json=body(profile="work", output_dir=str(good)))
    assert jobs_api.post("/api/jobs", json=body(profile="work", output_dir="relative")).status_code == 422
    assert jobs_api.get("/api/settings").json()["last_output_parent"] == str(good.resolve())
    wait_idle(jobs_api)


def test_corrupt_settings_file_via_api_is_no_preference(jobs_api):
    settings_file(jobs_api).write_text("{broken")
    r = jobs_api.get("/api/settings")
    assert r.status_code == 200 and r.json()["last_output_parent"] is None
