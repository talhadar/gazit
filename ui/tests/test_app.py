"""API tests for the app shell and plan preview. No network, no browser."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    return TestClient(app_mod.create_app())


RECT = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
    [35.20, 32.55], [35.30, 32.55], [35.30, 32.65], [35.20, 32.65], [35.20, 32.55]]]}}


def test_index_and_vendored_assets(client):
    assert client.get("/").status_code == 200
    for p in ("/static/app.js", "/static/app.css", "/static/vendor/leaflet.js", "/static/vendor/leaflet.css"):
        assert client.get(p).status_code == 200, p


def test_window_drop_is_tab_aware(client):
    """No JS runner here, so pin the wiring: a drop goes to the stats polygon only with the viewer open on the
    Statistics tab, and to the job area (readFile) everywhere else."""
    js = client.get("/static/app.js").text
    drop = js[js.index('window.addEventListener("drop"'):]
    drop = drop[:drop.index("});")]
    assert "dropsOnPolygon()" in drop and "loadPolygon(" in drop and "readFile(" in drop
    assert "viewer.open" in js.split("const dropsOnPolygon")[1].split("\n")[0]


def test_grid_served(client):
    r = client.get("/api/grid")
    assert r.status_code == 200
    feats = r.json()["features"]
    assert feats and {"tile", "epsg"} <= set(feats[0]["properties"])
    ids = {f["properties"]["tile"] for f in feats}
    assert not {"36SXD", "36SXC", "37QFV"} & ids  # sea-only and redundant coastal tiles
    assert {"36SXB", "36SYB", "36SYC"} <= ids


def test_offshore_area_cannot_be_planned_as_a_tile_or_queued(client, monkeypatch):
    aoi = {"type": "Polygon", "coordinates": [[
        [34.5, 34.8], [34.51, 34.8], [34.51, 34.81], [34.5, 34.81], [34.5, 34.8],
    ]]}  # inside formerly selectable offshore tile 36SXD only
    body = {"aoi": aoi, "start": "2020-03", "end": "2020-03"}
    model = {"id": "test", "run": "test", "classes": {}, "refinement": None}
    monkeypatch.setattr(app_mod, "latest_model", lambda: model)

    preview = client.post("/api/plan", json=body)
    assert preview.status_code == 200
    assert preview.json()["tiles"]["selected"] == [] and preview.json()["composites"] == []
    job = client.post("/api/jobs", json=body)
    assert job.status_code == 422 and "does not overlap any supported tile" in job.json()["detail"]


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


def test_plan_cadence_and_validation(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    body = {"aoi": aoi, "start": "2019-06-10", "end": "2020-08-02", "every_months": 1}
    p = client.post("/api/plan", json=body).json()
    assert p["every_months"] == 1 and len(p["months"]) == 15
    p = client.post("/api/plan", json={**body, "every_months": 12}).json()
    assert [(m["year"], m["month"]) for m in p["months"]] == [(2019, 6), (2020, 6)]
    assert p["summary"]["composites"] == 2 * len(p["tiles"]["selected"])
    r = client.post("/api/plan", json={**body, "every_months": 3})
    assert r.status_code == 422 and "1, 6, 12" in r.json()["detail"]


def test_plan_end_before_start_is_empty_and_future_is_flagged(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    r = client.post("/api/plan", json={"aoi": aoi, "start": "2020-06", "end": "2020-01", "every_months": 1})
    assert r.status_code == 200 and r.json()["months"] == []
    r = client.post("/api/plan", json={"aoi": aoi, "start": "2020-06", "end": "2999-01", "every_months": 1})
    assert r.status_code == 200 and r.json()["summary"]["future"] > 0


def test_plan_summary_and_tiles(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    r = client.post("/api/plan", json={"aoi": aoi, "start": "2020-03-10", "end": "2020-05-02", "every_months": 1, "name": "Jezreel valley"})
    assert r.status_code == 200
    p = r.json()
    assert [m["month"] for m in p["months"]] == [3, 4, 5]
    assert p["name"] == "Jezreel_valley"
    n_tiles = len(p["tiles"]["selected"])
    assert p["summary"] == {"composites": 3 * n_tiles, "cached": 0, "to_build": 3 * n_tiles, "future": 0,
                          "months": 3, "reused_months": 0}
    assert p["summary_text"].startswith(f"{3 * n_tiles} composites, 0 cached, {3 * n_tiles} to build")
    assert p["needs_confirmation"] is False


def test_plan_sees_cached_composites(client, tmp_path):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    first = client.post("/api/plan", json={"aoi": aoi, "start": "2020-03", "end": "2020-03", "every_months": 1}).json()
    tile = first["tiles"]["selected"][0]["tile"]
    from landcover.paths import composite_path
    composite_path(tile, 2020, 3).write_text("x")
    again = client.post("/api/plan", json={"aoi": aoi, "start": "2020-03", "end": "2020-03", "every_months": 1}).json()
    assert again["summary"]["cached"] == 1


def test_plan_confirmation_above_twenty(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    p = client.post("/api/plan", json={"aoi": aoi, "start": "2018-01", "end": "2019-12", "every_months": 1}).json()
    assert p["summary"]["to_build"] == 24 * len(p["tiles"]["selected"]) > 20
    assert p["needs_confirmation"] is True and p["confirm_above"] == 20


def test_plan_errors(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    assert client.post("/api/plan", json={"aoi": aoi, "start": "2020-03", "end": ""}).status_code == 422
    assert client.post("/api/plan", json={"start": "2020-03", "end": "2020-03", "every_months": 1}).status_code == 422


def test_plan_flags_future_months(client):
    aoi = client.post("/api/aoi", json=RECT).json()["aoi"]
    p = client.post("/api/plan", json={"aoi": aoi, "start": "2099-01", "end": "2099-02", "every_months": 1}).json()
    assert p["summary"]["composites"] == 0 and p["summary"]["future"] > 0
    assert any("future" in w for w in p["warnings"])


def test_default_bind_is_loopback():
    from landcover_ui import __main__ as m
    import inspect
    assert 'default="127.0.0.1"' in inspect.getsource(m)
