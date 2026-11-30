"""Viewer, render, stats, inspect, compare, export and the raster picker on S3 results; derived caches."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("rasterio")
from fastapi.testclient import TestClient  # noqa: E402

from landcover.paths import storage  # noqa: E402
from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import classmap, picker, rasters, render  # noqa: E402

from ui.tests.test_jobs import AOI  # noqa: E402
from ui.tests.test_jobs_s3 import BUCKET, keys, s3  # noqa: E402,F401
from ui.tests.test_phase7 import creds_file, runs  # noqa: E402,F401
from ui.tests.test_phase8 import write_class, write_image  # noqa: E402


@pytest.fixture()
def api(s3, runs, creds_file):
    svc = app_mod.Services(executor=lambda *a: 0, checker=lambda p: {"ok": True, "message": "ok"})
    with TestClient(app_mod.create_app(svc), client=("127.0.0.1", 50000)) as c:
        c.svc, c.s3 = svc, s3
        yield c


def centre(b):
    return (b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2


def put_tif(ref, writer):
    with ref.write() as p:
        writer(p)


def make_job(api):
    s = api.svc.get()
    plan = {"projection": {"epsg": 32636}, "tiles": {"selected": [{"tile": "36SYC"}]},
            "months": [{"year": 2021, "month": 3}, {"year": 2021, "month": 4}]}
    j = s.store.create(AOI, plan, name="field", config="x.yaml",
                       model={"id": "m", "run": "r", "classes": {"0": "water", "1": "agri", "2": "human"}},
                       options={"refine": False})
    out = s.store.results_dir(j)
    assert out.local_path() is None                       # results are on S3
    for m in j["months"]:
        stem = f"field_{m['year']}{m['month']:02d}"
        put_tif(out / f"{stem}_class.tif", write_class)
        put_tif(out / f"{stem}.tif", write_image)
        m["status"] = "done"
        m["outputs"] = {"image": f"{stem}.tif", "class_map": f"{stem}_class.tif"}
    s.store.save(j)
    return j, out


def test_job_endpoints_work_on_s3_results(api):
    j, out = make_job(api)
    jid = j["id"]
    before = keys(api.s3)
    v = api.get(f"/api/jobs/{jid}/viewer").json()
    assert [m["key"] for m in v["months"]] == ["202103", "202104"]
    assert {r["code"] for r in v["legend"]} >= {0, 1}
    assert api.get(f"/api/jobs/{jid}/render/202103/class.png").status_code == 200
    assert api.get(f"/api/jobs/{jid}/stats/202103").json()["total"] > 0
    lat, lng = centre(v["months"][0]["bounds"])
    r = api.get(f"/api/jobs/{jid}/inspect/202103", params={"lat": lat, "lng": lng})
    assert r.status_code == 200 and r.json()["inside"]
    a, b = f"job:{jid}/202103", f"job:{jid}/202104"
    assert api.get("/api/compare", params={"a": a, "b": b}).json()["transitions"]["available"]
    for ep in ("excel", "bar", "flow"):
        assert api.get(f"/api/export/{ep}", params={"a": a, "b": b}).status_code == 200
    assert keys(api.s3) == before                          # results folder not polluted by caches


def test_caches_live_in_the_cache_area_keyed_by_identity(api):
    j, out = make_job(api)
    src = out / "field_202103_class.tif"
    png = render.render_png(src, "class")
    counts = classmap.cache_path(src)
    classmap.cached_count_classes(src)
    root = storage().resolved_cache_root
    assert root in png.parents and root in counts.parents and counts.exists()
    assert render.render_png(src, "class") == png          # same identity -> same file
    before_id = rasters.identity(src)
    put_tif(src, lambda p: write_class(p, extra=(slice(0, 3), slice(0, 3))))     # overwritten in place
    assert rasters.identity(src) != before_id
    assert render.render_png(src, "class") != png          # re-rendered, not served stale
    assert classmap.cached_count_classes(src)["counts"].get(4) == 9


def test_picker_opens_s3_class_maps_and_lists_them(api):
    j, out = make_job(api)
    uri = (out / "field_202103_class.tif").uri
    v = api.get("/api/raster/viewer", params={"path": uri}).json()
    assert v["path"] == uri and v["months"][0]["bounds"]
    assert api.get("/api/raster/render/class.png", params={"path": uri}).status_code == 200
    assert api.get("/api/raster/stats", params={"path": uri}).json()["total"] > 0
    lat, lng = centre(v["months"][0]["bounds"])
    assert api.get("/api/raster/inspect", params={"path": uri, "lat": lat, "lng": lng}).json()["inside"]
    listed = api.get("/api/class-maps").json()
    assert uri in {m["path"] for g in listed["groups"] for m in g["maps"]}
    two = api.get("/api/raster/viewer", params={"path": [uri, (out / "field_202104_class.tif").uri]}).json()
    assert two["multi"] and len(two["months"]) == 2


def test_picker_refuses_s3_outside_known_results_and_non_tifs(api):
    j, out = make_job(api)
    api.s3.put_object(Bucket=BUCKET, Key="elsewhere/x_class.tif", Body=b"x")
    r = api.get("/api/raster/stats", params={"path": f"s3://{BUCKET}/elsewhere/x_class.tif"})
    assert r.status_code == 403
    r = api.get("/api/raster/stats", params={"path": (out / "nope_class.tif").uri})
    assert r.status_code == 404
    r = api.get("/api/raster/stats", params={"path": (out / "field_202103.stats.json").uri})
    assert r.status_code == 422
    r = api.get("/api/raster/stats", params={"path": f"s3://{BUCKET}/../x.tif"})
    assert r.status_code in (403, 422)


def test_resolve_allowed_returns_refs_for_local_and_s3(api, tmp_path):
    j, out = make_job(api)
    ref = picker.resolve_allowed((out / "field_202103_class.tif").uri, [out.uri])
    assert ref.uri == (out / "field_202103_class.tif").uri
    assert picker.classify(ref) == "class"
    cls, img = picker.class_and_image(ref)
    assert cls.uri == ref.uri
