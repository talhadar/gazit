"""Phase 5 of 'choose results folder': the folder browser API (list, shortcuts, mkdir) and its loopback-only rule."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import fsbrowse  # noqa: E402

from ui.tests.test_phase7 import api, creds_file, runs  # noqa: E402,F401


def local(api):
    """A client the server sees as 127.0.0.1 (TestClient's default peer is 'testclient')."""
    with TestClient(app_mod.create_app(api.svc), client=("127.0.0.1", 50000)) as c:
        yield c


@pytest.fixture()
def lc(api):
    yield from local(api)


def test_lists_only_folders_sorted_and_skips_hidden(lc, tmp_path):
    base = tmp_path / "browse"
    for n in ["beta", "Alpha", "gamma", ".hidden", "$RECYCLE.BIN"]:
        (base / n).mkdir(parents=True)
    (base / "file.txt").write_text("x")
    r = lc.get("/api/fs/dirs", params={"path": str(base)})
    assert r.status_code == 200
    j = r.json()
    assert j["path"] == str(base.resolve())
    assert j["parent"] == str(base.resolve().parent)
    assert j["dirs"] == ["Alpha", "beta", "gamma"]
    assert j["error"] is None


def test_default_path_is_home_and_shortcuts_present(lc, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    j = lc.get("/api/fs/dirs").json()
    assert j["path"] == str(tmp_path.resolve())
    labels = [s["label"] for s in j["shortcuts"]]
    assert "Home" in labels and "Data folder" in labels
    data = next(s for s in j["shortcuts"] if s["label"] == "Data folder")
    assert data["path"] == lc.get("/api/settings").json()["default_output_parent"]
    assert len(labels) >= 3                      # a root or drive or volume as well


def test_relative_path_is_422(lc):
    assert lc.get("/api/fs/dirs", params={"path": "relative/dir"}).status_code == 422


def test_missing_or_file_path_reports_error_not_5xx(lc, tmp_path):
    j = lc.get("/api/fs/dirs", params={"path": str(tmp_path / "nope")}).json()
    assert j["error"] and j["dirs"] == []
    f = tmp_path / "f.txt"
    f.write_text("x")
    assert lc.get("/api/fs/dirs", params={"path": str(f)}).json()["error"] == "not a folder"


def test_unreadable_folder_is_a_message(lc, tmp_path):
    import os
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("permission bits are not enforced here")
    d = tmp_path / "locked"
    d.mkdir()
    d.chmod(0)
    try:
        j = lc.get("/api/fs/dirs", params={"path": str(d)})
        assert j.status_code == 200 and "permission denied" in j.json()["error"]
    finally:
        d.chmod(0o700)


def test_root_has_no_parent(lc):
    import pathlib
    root = pathlib.Path(pathlib.Path.home().anchor)
    assert lc.get("/api/fs/dirs", params={"path": str(root)}).json()["parent"] is None


def test_mkdir_creates_and_returns_path(lc, tmp_path):
    r = lc.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": "  client A  "})
    assert r.status_code == 200
    assert r.json()["path"] == str((tmp_path / "client A").resolve())
    assert (tmp_path / "client A").is_dir()


@pytest.mark.parametrize("name", ["", "   ", None, 5, "a/b", "a\\b", "..", ".", "con", "NUL.txt", "bad:name",
                                  "trail.", "x" * 300])
def test_mkdir_rejects_bad_names(lc, tmp_path, name):
    r = lc.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": name})
    assert r.status_code == 422 and r.json()["detail"]
    assert not any(p.is_dir() for p in tmp_path.iterdir() if p.name in {"a", "b", "con", "NUL.txt", "trail."})


def test_mkdir_rejects_relative_missing_parent_and_existing(lc, tmp_path):
    assert lc.post("/api/fs/mkdir", json={"parent": "rel", "name": "x"}).status_code == 422
    assert lc.post("/api/fs/mkdir", json={"parent": str(tmp_path / "gone"), "name": "x"}).status_code == 422
    (tmp_path / "there").mkdir()
    r = lc.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": "there"})
    assert r.status_code == 422 and "already exists" in r.json()["detail"]


def test_non_loopback_clients_get_403(api, tmp_path):
    # TestClient's default peer address is "testclient": not a loopback address
    assert api.get("/api/fs/dirs", params={"path": str(tmp_path)}).status_code == 403
    r = api.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": "x"})
    assert r.status_code == 403
    assert not (tmp_path / "x").exists()
    with TestClient(app_mod.create_app(api.svc), client=("192.168.1.20", 4000)) as c:
        assert c.get("/api/fs/dirs").status_code == 403
        assert c.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": "x"}).status_code == 403


@pytest.mark.parametrize("host,ok", [("127.0.0.1", True), ("127.5.4.3", True), ("::1", True),
                                     ("::ffff:127.0.0.1", True), ("localhost", True),
                                     ("10.0.0.2", False), ("::ffff:10.0.0.2", False), ("testclient", False),
                                     ("", False), (None, False)])
def test_is_loopback(host, ok):
    assert fsbrowse.is_loopback(host) is ok
