"""POST /api/stats-polygon: register a single polygon for clipped statistics. No network, no browser."""
import math

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import polygons  # noqa: E402


@pytest.fixture()
def client():
    return TestClient(app_mod.create_app())


def box_geojson(x0=35.2, y0=32.55, x1=35.3, y1=32.65):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def register(client, geojson, filename="field.geojson"):
    return client.post("/api/stats-polygon", json={"geojson": geojson, "filename": filename})


def test_registers_a_polygon_and_returns_name_geometry_and_exact_area(client):
    r = register(client, box_geojson())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"id", "name", "geojson", "area_m2", "warnings"}
    assert body["name"] == "field.geojson" and body["warnings"] == []
    assert body["geojson"]["geometry"]["type"] == "Polygon"
    R = 6371008.8   # spherical rectangle formula; the ellipsoid differs by < 0.5 %
    expected = R * R * math.radians(0.1) * (math.sin(math.radians(32.65)) - math.sin(math.radians(32.55)))
    assert body["area_m2"] == pytest.approx(expected, rel=5e-3)


def test_feature_name_property_wins_over_the_file_name(client):
    feat = {"type": "Feature", "properties": {"name": "North field"}, "geometry": box_geojson()}
    assert register(client, feat).json()["name"] == "North field"


def test_registering_the_same_geometry_twice_gives_the_same_id_and_it_survives_a_restart(client):
    first = register(client, box_geojson()).json()
    again = register(TestClient(app_mod.create_app()), box_geojson(), "other-name.geojson").json()
    assert first["id"] == again["id"]
    assert register(client, box_geojson(35.2, 32.55, 35.31, 32.65)).json()["id"] != first["id"]
    stored = polygons.load(first["id"])      # a fresh read, as a restarted server would do
    assert stored["geometry"]["type"] == "Polygon"
    assert stored["geometry"]["coordinates"][0][0] == pytest.approx([35.2, 32.55])


def test_same_boundary_wound_differently_or_started_elsewhere_gets_the_same_id(client):
    ring = [[35.2, 32.55], [35.3, 32.55], [35.3, 32.65], [35.2, 32.65], [35.2, 32.55]]
    reversed_ring = ring[::-1]
    shifted = [ring[2], ring[3], ring[0], ring[1], ring[2]]
    ids = {register(client, {"type": "Polygon", "coordinates": [r]}).json()["id"] for r in (ring, reversed_ring, shifted)}
    assert len(ids) == 1


def test_a_file_just_under_five_megabytes_is_accepted(client):
    base = '{"type":"Polygon","coordinates":[[[35.2,32.55],[35.3,32.55],[35.3,32.65],[35.2,32.65],[35.2,32.55]]]}'
    file_text = base + " " * (5 * 1024 * 1024 - 10 - len(base))      # a 5 MB-less-10-bytes GeoJSON file
    body = '{"filename":"edge.geojson","geojson":' + file_text + "}"      # the request adds the wrapper on top
    assert len(file_text) < 5 * 1024 * 1024 < len(body)
    r = client.post("/api/stats-polygon", content=body.encode(), headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text


def test_unknown_id_is_not_found():
    with pytest.raises(LookupError):
        polygons.load("0123456789abcdef")
    with pytest.raises(LookupError):
        polygons.load("../../etc/passwd")


def test_two_polygons_are_rejected_with_the_count(client):
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": box_geojson()}, {"type": "Feature", "geometry": box_geojson(36, 32, 36.1, 32.1)}]}
    r = register(client, fc)
    assert r.status_code == 422 and "this file has 2 polygons; load one" in r.json()["detail"]


def test_no_polygon_and_warnings_for_ignored_points(client):
    r = register(client, {"type": "Point", "coordinates": [35, 32]})
    assert r.status_code == 422 and "no polygon" in r.json()["detail"]
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": box_geojson()}, {"type": "Feature", "geometry": {"type": "Point", "coordinates": [35, 32]}}]}
    body = register(client, fc).json()
    assert len(body["warnings"]) == 1 and "Point" in body["warnings"][0]


def test_invalid_json_is_reported_as_invalid_json(client):
    r = client.post("/api/stats-polygon", content=b"{nope", headers={"content-type": "application/json"})
    assert r.status_code == 422 and "invalid JSON" in r.json()["detail"]
    r = client.post("/api/stats-polygon", json={"filename": "x.geojson"})
    assert r.status_code == 422


def test_bodies_over_five_megabytes_are_rejected(client):
    big = {"geojson": box_geojson(), "filename": "x" * (5 * 1024 * 1024 + 8192)}
    r = client.post("/api/stats-polygon", json=big)
    assert r.status_code == 413
