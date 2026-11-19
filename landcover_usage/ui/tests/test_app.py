"""API tests for the app shell and plan preview. No network, no browser."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))   # empty data dir -> nothing cached
    return TestClient(app_mod.create_app())


RECT = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
    [35.20, 32.55], [35.30, 32.55], [35.30, 32.65], [35.20, 32.65], [35.20, 32.55]]]}}


def test_index_and_vendored_assets(client):
    assert client.get("/").status_code == 200
    for p in ("/static/app.js", "/static/app.css", "/static/vendor/leaflet.js", "/static/vendor/leaflet.css"):
        assert client.get(p).status_code == 200, p


def test_grid_served(client):
    r = client.get("/api/grid")
    assert r.status_code == 200
    feats = r.json()["features"]
    assert feats and {"tile", "epsg"} <= set(feats[0]["properties"])


def test_basemaps_from_config_without_code_change(client, tmp_path, monkeypatch):
    cfg = tmp_path / "bm.json"
    cfg.write_text(json.dumps({"basemaps": [{"id": "ortho", "name": "National ortho", "url": "https://x/{z}/{x}/{y}.png"}]}))
    monkeypatch.setenv("LANDCOVER_BASEMAPS", str(cfg))
    body = client.get("/api/basemaps").json()
    assert [b["id"] for b in body["basemaps"]] == ["ortho"] and body["default"] == "ortho"


def test_default_basemaps_include_osm_and_esri(client):
    ids = [b["id"] for b in client.get("/api/basemaps").json()["basemaps"]]
    assert "osm" in ids and "esri-imagery" in ids


def test_aoi_normalises_and_warns(client):
    fc = {"type": "FeatureCollection", "features": [
        RECT, {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [35, 32]}}]}
    r = client.post("/api/aoi", json=fc)
    assert r.status_code == 200
    body = r.json()
    assert body["aoi"]["geometry"]["type"] == "Polygon"
    assert any("Point" in w for w in body["warnings"])
    assert body["bbox"] == pytest.approx([35.2, 32.55, 35.3, 32.65])


def test_aoi_without_polygon_is_a_clear_error(client):
    r = client.post("/api/aoi", json={"type": "Point", "coordinates": [35, 32]})
    assert r.status_code == 422 and "no polygon" in r.json()["detail"]


def test_aoi_invalid_json_and_non_object(client):
    assert client.post("/api/aoi", content=b"{nope", headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/api/aoi", json=[1, 2]).status_code == 422


def test_plan_endpoints_mode_and_validation(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    body = {"aoi": aoi, "date_from": "2019-06-10", "date_to": "2020-08-02"}
    p = client.post("/api/plan", json=body).json()
    assert p["months_mode"] == "range" and len(p["months"]) == 15
    p = client.post("/api/plan", json={**body, "months_mode": "endpoints"}).json()
    assert p["months_mode"] == "endpoints"
    assert [(m["year"], m["month"]) for m in p["months"]] == [(2019, 6), (2020, 8)]
    assert p["summary"]["composites"] == 2 * len(p["tiles"]["selected"])
    assert client.post("/api/plan", json={**body, "months_mode": "weekly"}).status_code == 422


def test_plan_endpoint_errors_use_the_date_error_shape(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    base = {"aoi": aoi, "months_mode": "endpoints"}
    cases = [
        ({"date_from": "2020-06-02", "date_to": "2020-06-28"}, "both in 2020-06"),
        ({"date_from": "2020-06", "date_to": "2999-01"}, "end month 2999-01 is in the future"),
        ({"date_from": "2999-01", "date_to": "2999-05"}, "start month 2999-01 is in the future"),
        ({"date_from": "2020-06", "date_to": "2020-01"}, "before"),
    ]
    for dates, text in cases:
        r = client.post("/api/plan", json={**base, **dates})
        assert r.status_code == 422 and text in r.json()["detail"], (dates, r.text)
    # range mode: before-error still applies, future months are only warned about
    r = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-06", "date_to": "2020-01"})
    assert r.status_code == 422
    r = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-06", "date_to": "2999-01"})
    assert r.status_code == 200 and r.json()["summary"]["future"] > 0


def test_plan_summary_and_tiles(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    r = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-03-10", "date_to": "2020-05-02", "name": "Jezreel valley"})
    assert r.status_code == 200
    p = r.json()
    assert [m["month"] for m in p["months"]] == [3, 4, 5]
    assert p["name"] == "Jezreel_valley"
    n_tiles = len(p["tiles"]["selected"])
    assert p["summary"] == {"composites": 3 * n_tiles, "cached": 0, "to_build": 3 * n_tiles, "future": 0}
    assert p["summary_text"].startswith(f"{3 * n_tiles} composites, 0 cached, {3 * n_tiles} to build")
    assert p["needs_confirmation"] is False


def test_plan_sees_cached_composites(client, tmp_path):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    first = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-03", "date_to": "2020-03"}).json()
    tile = first["tiles"]["selected"][0]["tile"]
    f = tmp_path / "composites" / tile / f"{tile}_202003.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    again = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-03", "date_to": "2020-03"}).json()
    assert again["summary"]["cached"] == 1


def test_plan_confirmation_above_twenty(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    p = client.post("/api/plan", json={"aoi": aoi, "date_from": "2018-01", "date_to": "2019-12"}).json()
    assert p["summary"]["to_build"] == 24 * len(p["tiles"]["selected"]) > 20
    assert p["needs_confirmation"] is True and p["confirm_above"] == 20


def test_plan_errors(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    r = client.post("/api/plan", json={"aoi": aoi, "date_from": "2020-05", "date_to": "2020-03"})
    assert r.status_code == 422 and "before" in r.json()["detail"]
    assert client.post("/api/plan", json={"aoi": aoi, "date_from": "", "date_to": "2020-03"}).status_code == 422
    assert client.post("/api/plan", json={"date_from": "2020-03", "date_to": "2020-03"}).status_code == 422


def test_plan_flags_future_months(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    p = client.post("/api/plan", json={"aoi": aoi, "date_from": "2099-01", "date_to": "2099-02"}).json()
    assert p["summary"]["composites"] == 0 and p["summary"]["future"] > 0
    assert any("future" in w for w in p["warnings"])


def test_default_bind_is_loopback():
    from landcover_ui import __main__ as m
    import inspect
    assert 'default="127.0.0.1"' in inspect.getsource(m)
