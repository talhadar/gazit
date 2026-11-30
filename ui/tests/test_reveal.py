"""Phase 6 of 'choose results folder': Show in folder (reveal) opens only the stored results path, local clients only."""
import shutil

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import fsbrowse  # noqa: E402

from ui.tests.test_results_folder import api, make_job  # noqa: E402,F401


@pytest.fixture()
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(fsbrowse.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    return calls


def local(api):
    return TestClient(app_mod.create_app(api.svc), client=("127.0.0.1", 50000))


def test_reveal_opens_only_the_stored_results_folder(api, launched):
    j, out = make_job(api, True)
    with local(api) as lc:
        r = lc.post(f"/api/jobs/{j['id']}/reveal", json={"path": "/etc"})   # a client path must be ignored
    assert r.status_code == 200
    assert r.json()["path"] == str(out)
    assert len(launched) == 1 and launched[0][1:] == [str(out)]
    assert launched[0][0] in {"open", "explorer", "xdg-open"}


def test_reveal_works_for_a_legacy_job_in_its_own_folder(api, launched):
    j, out = make_job(api, False, legacy=True)
    with local(api) as lc:
        assert lc.post(f"/api/jobs/{j['id']}/reveal").status_code == 200
    assert launched[0][1:] == [str(out)]


def test_reveal_missing_folder_is_404_and_launches_nothing(api, launched):
    j, out = make_job(api, True)
    shutil.rmtree(out)
    with local(api) as lc:
        r = lc.post(f"/api/jobs/{j['id']}/reveal")
    assert r.status_code == 404 and r.json()["detail"] == "folder not found"
    assert launched == []


def test_reveal_unknown_job_is_404(api, launched):
    with local(api) as lc:
        assert lc.post("/api/jobs/nope/reveal").status_code == 404
    assert launched == []


def test_reveal_from_non_loopback_client_is_403(api, launched):
    j, _ = make_job(api, True)
    assert api.post(f"/api/jobs/{j['id']}/reveal").status_code == 403      # TestClient peer is "testclient"
    with TestClient(app_mod.create_app(api.svc), client=("192.168.1.20", 4000)) as c:
        assert c.post(f"/api/jobs/{j['id']}/reveal").status_code == 403
    assert launched == []


@pytest.mark.parametrize("platform,cmd", [("darwin", "open"), ("win32", "explorer"), ("linux", "xdg-open")])
def test_file_manager_command_per_platform(monkeypatch, tmp_path, platform, cmd):
    seen = []
    monkeypatch.setattr(fsbrowse.subprocess, "Popen", lambda c, **kw: seen.append(c))
    monkeypatch.setattr(fsbrowse.sys, "platform", platform)
    fsbrowse.open_in_file_manager(tmp_path)
    assert seen == [[cmd, str(tmp_path)]]
