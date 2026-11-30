"""Folder browser S3 place (prefix listing, implicit 'new folder') and reveal on S3 results."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import fsbrowse  # noqa: E402

from ui.tests.test_jobs_s3 import BUCKET, s3  # noqa: E402,F401
from ui.tests.test_phase7 import creds_file, runs  # noqa: E402,F401


@pytest.fixture()
def lc(s3, runs, creds_file):
    svc = app_mod.Services(executor=lambda *a: 0, checker=lambda p: {"ok": True, "message": "ok"})
    with TestClient(app_mod.create_app(svc), client=("127.0.0.1", 50000)) as c:
        c.svc, c.s3 = svc, s3
        yield c


def put(client, *keys):
    for k in keys:
        client.put_object(Bucket=BUCKET, Key=k, Body=b"x")


def test_settings_names_the_s3_bucket(lc):
    assert lc.get("/api/settings").json()["s3_bucket"] == BUCKET


def test_lists_prefixes_not_objects_sorted(lc):
    put(lc.s3, "beta/a.txt", "Alpha/b/c.txt", "gamma/x", "top.txt")
    j = lc.get("/api/s3/dirs").json()
    assert j["bucket"] == BUCKET and j["prefix"] == "" and j["uri"] == f"s3://{BUCKET}"
    assert j["parent"] is None and j["error"] is None
    assert j["dirs"] == ["Alpha", "beta", "gamma"]


def test_lists_nested_prefix_with_parent(lc):
    put(lc.s3, "a/b/c/x", "a/b/d/y", "a/b/file")
    j = lc.get("/api/s3/dirs", params={"prefix": "a/b/"}).json()
    assert j["prefix"] == "a/b" and j["uri"] == f"s3://{BUCKET}/a/b" and j["parent"] == "a"
    assert j["dirs"] == ["c", "d"]
    assert lc.get("/api/s3/dirs", params={"prefix": "a"}).json()["parent"] == ""


def test_empty_prefix_lists_nothing_without_error(lc):
    j = lc.get("/api/s3/dirs", params={"prefix": "nothing/here"}).json()
    assert j["dirs"] == [] and j["error"] is None


@pytest.mark.parametrize("prefix", ["../x", "a/../b", "/abs", "a//b"])
def test_bad_prefix_is_422(lc, prefix):
    assert lc.get("/api/s3/dirs", params={"prefix": prefix}).status_code == 422


def test_new_folder_is_an_implicit_prefix(lc):
    r = lc.post("/api/s3/mkdir", json={"prefix": "out", "name": "  client A "})
    assert r.status_code == 200
    assert r.json() == {"prefix": "out/client A", "uri": f"s3://{BUCKET}/out/client A"}
    keys = lc.s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])
    assert keys == []                           # nothing is written


@pytest.mark.parametrize("name", ["", "  ", None, 5, "a/b", ".."])
def test_new_folder_rejects_bad_names(lc, name):
    assert lc.post("/api/s3/mkdir", json={"prefix": "", "name": name}).status_code == 422


def test_new_folder_that_exists_is_422(lc):
    put(lc.s3, "out/there/x")
    r = lc.post("/api/s3/mkdir", json={"prefix": "out", "name": "there"})
    assert r.status_code == 422 and "already exists" in r.json()["detail"]


def test_s3_browsing_is_loopback_only(s3, runs, creds_file):
    svc = app_mod.Services(executor=lambda *a: 0, checker=lambda p: {"ok": True, "message": "ok"})
    with TestClient(app_mod.create_app(svc)) as c:       # peer "testclient"
        assert c.get("/api/s3/dirs").status_code == 403
        assert c.post("/api/s3/mkdir", json={"prefix": "", "name": "x"}).status_code == 403


def test_reveal_on_s3_results_returns_the_uri_and_opens_nothing(lc, monkeypatch):
    opened = []
    monkeypatch.setattr(fsbrowse.subprocess, "Popen", lambda cmd, **kw: opened.append(cmd))
    s = lc.svc.get()
    parent = f"s3://{BUCKET}/results"
    job = s.store.create({"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]},
                         {"projection": {"epsg": 32636}, "tiles": {"selected": [{"tile": "36SYC"}]},
                          "months": [{"year": 2021, "month": 3}]},
                         name="field", config="x.yaml", output_parent=parent)
    r = lc.post(f"/api/jobs/{job['id']}/reveal")
    assert r.status_code == 200
    assert r.json()["uri"] == f"{parent}/{job['id']}" and r.json()["opened"] is False
    assert opened == []


def test_reveal_on_s3_results_works_for_remote_clients_too(lc, s3):
    s = lc.svc.get()
    job = s.store.create({"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]},
                         {"projection": {"epsg": 32636}, "tiles": {"selected": [{"tile": "36SYC"}]},
                          "months": [{"year": 2021, "month": 3}]},
                         name="field", config="x.yaml", output_parent=f"s3://{BUCKET}/results")
    with TestClient(app_mod.create_app(lc.svc)) as remote:
        assert remote.post(f"/api/jobs/{job['id']}/reveal").json()["uri"].startswith("s3://")
