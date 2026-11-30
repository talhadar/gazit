"""Place search (phase 1): geocoder mocked at the HTTP layer, no network."""
import time

import pytest
import requests

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
responses = pytest.importorskip("responses")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import places  # noqa: E402

from landcover.paths import land_mask_extent_path, land_mask_path, storage  # noqa: E402


def places_dir():
    return storage().resolved_cache_root / "places"


GEOCODER = "https://geocoder.test"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_GEOCODER_URL", GEOCODER + "/")
    monkeypatch.setattr(places, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(places, "_search_cache", {})
    monkeypatch.setattr(places, "_last_call", 0.0)    # an earlier test may leave a faked clock behind
    return TestClient(app_mod.create_app())


SEARCH = [
    {"osm_type": "relation", "osm_id": 1473946, "boundingbox": ["32.5", "32.9", "34.9", "35.3"],
     "name": "Haifa District", "namedetails": {"name": "מחוז חיפה", "name:en": "Haifa District"}},
    {"osm_type": "node", "osm_id": 5, "boundingbox": ["32.8", "32.8", "35.0", "35.0"], "name": "Haifa"},
    {"osm_type": "way", "osm_id": 77, "boundingbox": ["32.0", "32.1", "34.0", "34.1"], "name": "Haifa Park"},
]
POLY = {"type": "Polygon", "coordinates": [[[35.2, 32.55], [35.3, 32.55], [35.3, 32.65], [35.2, 32.65], [35.2, 32.55]]]}


@responses.activate
def test_search_returns_outlined_candidates_only(client):
    responses.get(GEOCODER + "/search", json=SEARCH)
    cands = client.get("/api/places/search", params={"q": "Haifa District"}).json()["candidates"]
    assert [c["osm_ref"] for c in cands] == ["R1473946", "W77"]
    assert cands[0]["name_en"] == "Haifa District"
    assert cands[0]["bbox"] == [34.9, 32.5, 35.3, 32.9]
    call = responses.calls[0].request
    assert call.headers["User-Agent"].startswith("landcover-ui")
    assert "q=Haifa+District" in call.url and "namedetails=1" in call.url


@responses.activate
def test_back_to_back_searches_are_spaced_by_the_rate_limit(client, monkeypatch):
    monkeypatch.setattr(places, "MIN_INTERVAL_S", 1.0)
    monkeypatch.setattr(places, "_last_call", 0.0)
    responses.get(GEOCODER + "/search", json=SEARCH)
    t0 = time.monotonic()
    assert client.get("/api/places/search", params={"q": "a"}).status_code == 200
    assert client.get("/api/places/search", params={"q": "b"}).status_code == 200
    assert time.monotonic() - t0 >= 1.0


@responses.activate
def test_boundary_round_trips_through_aoi_and_plan(client):
    responses.get(GEOCODER + "/lookup", json={"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "x"}, "geometry": POLY}]})
    r = client.get("/api/places/boundary/R1473946")
    assert r.status_code == 200 and r.json()["type"] == "Feature"
    assert "osm_ids=R1473946" in responses.calls[0].request.url
    aoi = client.post("/api/aoi", json=r.json())
    assert aoi.status_code == 200
    plan = client.post("/api/plan", json={"aoi": aoi.json()["aoi"], "start": "2020-01-01", "end": "2020-03-01", "every_months": 1})
    assert plan.status_code == 200 and plan.json()["tiles"]["selected"]


@responses.activate
def test_boundary_rejects_bad_ref_and_missing_outline(client):
    assert client.get("/api/places/boundary/xyz").status_code == 422
    responses.get(GEOCODER + "/lookup", json={"type": "FeatureCollection", "features": []})
    assert client.get("/api/places/boundary/R9").status_code == 404


@responses.activate
def test_geocoder_failure_is_503_and_health_unaffected(client):
    responses.get(GEOCODER + "/search", status=429)
    r = client.get("/api/places/search", params={"q": "x"})
    assert r.status_code == 503 and "busy" in r.json()["detail"]
    assert client.get("/api/health").json()["ok"] is True


# --- phase 2: bilingual names, type badges, parents ---------------------------------------------

def _item(ref, *, names, addresstype, address, name="x", osm_type="relation"):
    return {"osm_type": osm_type, "osm_id": ref, "boundingbox": ["32.0", "32.1", "34.0", "34.1"], "name": name,
            "addresstype": addresstype, "type": "administrative", "namedetails": names, "address": address}


@responses.activate
def test_names_type_and_parents_come_from_the_geocoder(client):
    responses.get(GEOCODER + "/search", json=[
        _item(1, names={"name": "נצרת", "name:en": "Nazareth", "name:he": "נצרת"}, name="נצרת", addresstype="city",
              address={"city": "Nazareth", "state_district": "Northern District", "state": "Northern District",
                       "ISO3166-2-lvl4": "IL-Z", "country": "Israel", "country_code": "il"}),
        _item(2, names={"name": "Jerusalem", "name:he": "ירושלים"}, name="Jerusalem", addresstype="state_district",
              address={"state_district": "Jerusalem District", "country": "Israel", "country_code": "il"}),
    ])
    c = client.get("/api/places/search", params={"q": "נצרת"}).json()["candidates"]
    assert (c[0]["name_en"], c[0]["name_he"], c[0]["type"]) == ("Nazareth", "נצרת", "City")
    assert c[0]["parents"] == ["Northern District", "Israel"]
    assert (c[1]["name_en"], c[1]["name_he"], c[1]["type"]) == ("Jerusalem", "ירושלים", "District")
    assert "addressdetails=1" in responses.calls[0].request.url


@responses.activate
def test_name_fallbacks_and_identical_names(client):
    responses.get(GEOCODER + "/search", json=[
        _item(1, names={"name": "Haifa"}, addresstype="city", address={}),                   # no he, no en -> default
        _item(2, names={"name": "תל אביב"}, name="תל אביב", addresstype="city", address={}),   # Hebrew-only default
        _item(3, names={"name": "Eilat", "name:en": "Eilat", "name:he": "Eilat"}, addresstype="city", address={}),
        {"osm_type": "way", "osm_id": 4, "boundingbox": ["1", "2", "3", "4"], "name": "Bare"},  # no details at all
    ])
    c = client.get("/api/places/search", params={"q": "x"}).json()["candidates"]
    assert (c[0]["name_en"], c[0]["name_he"]) == ("Haifa", "")
    assert (c[1]["name_en"], c[1]["name_he"]) == ("תל אביב", "")
    assert c[2]["name_he"] == ""
    assert (c[3]["name_en"], c[3]["type"], c[3]["parents"]) == ("Bare", "", [])


# --- phase 3: coverage awareness ----------------------------------------------------------------

@responses.activate
def test_search_is_biased_to_the_grid_but_not_bounded(client):
    from urllib.parse import parse_qs, urlparse
    responses.get(GEOCODER + "/search", json=SEARCH)
    client.get("/api/places/search", params={"q": "Haifa"})
    qs = parse_qs(urlparse(responses.calls[0].request.url).query)
    x1, y1, x2, y2 = (float(v) for v in qs["viewbox"][0].split(","))
    minx, miny, maxx, maxy = places.grid_footprint().bounds
    assert (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)) == pytest.approx((minx, miny, maxx, maxy))
    assert "bounded" not in qs


@responses.activate
def test_in_coverage_flag_inside_and_outside_the_grid(client):
    minx, miny, maxx, maxy = places.grid_footprint().bounds
    pt = places.grid_footprint().representative_point()
    inside = [str(pt.y - .01), str(pt.y + .01), str(pt.x - .01), str(pt.x + .01)]
    outside = [str(maxy + 20), str(maxy + 21), str(maxx + 20), str(maxx + 21)]
    responses.get(GEOCODER + "/search", json=[
        {"osm_type": "relation", "osm_id": 1, "boundingbox": inside, "name": "In"},
        {"osm_type": "relation", "osm_id": 2, "boundingbox": outside, "name": "Out"},
    ])
    c = client.get("/api/places/search", params={"q": "x"}).json()["candidates"]
    assert [x["in_coverage"] for x in c] == [True, False]


@responses.activate
def test_out_of_coverage_boundary_loads_with_the_grid_warning(client):
    minx, miny, maxx, maxy = places.grid_footprint().bounds
    x, y = maxx + 20, maxy + 20
    poly = {"type": "Polygon", "coordinates": [[[x, y], [x + .1, y], [x + .1, y + .1], [x, y + .1], [x, y]]]}
    responses.get(GEOCODER + "/lookup", json={"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": poly}]})
    feat = client.get("/api/places/boundary/R3").json()
    aoi = client.post("/api/aoi", json=feat)
    assert aoi.status_code == 200
    plan = client.post("/api/plan", json={"aoi": aoi.json()["aoi"], "start": "2020-01-01", "end": "2020-03-01", "every_months": 1})
    assert plan.status_code == 200
    assert any("outside the tile grid" in w for w in plan.json()["warnings"])


def _wiggly_square(n=2000):
    """A square whose top edge has many tiny (~1 m) wiggles: lots of vertices, almost no shape."""
    import math
    top = [[35.2 + 0.1 * i / n, 32.65 + 1e-5 * math.sin(i)] for i in range(n, -1, -1)]
    return {"type": "Polygon", "coordinates": [[[35.2, 32.55], [35.3, 32.55], [35.3, 32.65]] + top[:-1] + [[35.2, 32.65], [35.2, 32.55]]]}


def test_simplified_boundary_is_valid_close_and_smaller():
    from shapely.geometry import shape
    raw = _wiggly_square()
    out = places.simplify_geometry(raw)
    a, b = shape(raw), shape(out)
    assert b.is_valid and b.geom_type == "Polygon"
    assert len(b.exterior.coords) < len(a.exterior.coords) / 10
    assert a.hausdorff_distance(b) <= places.SIMPLIFY_TOLERANCE_DEG


@responses.activate
def test_boundary_endpoint_returns_simplified_polygon_that_aoi_keeps(client):
    from shapely.geometry import shape
    raw = _wiggly_square()
    responses.get(GEOCODER + "/lookup", json={"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": raw}]})
    feat = client.get("/api/places/boundary/R1").json()
    assert len(shape(feat["geometry"]).exterior.coords) < len(shape(raw).exterior.coords) / 10
    aoi = client.post("/api/aoi", json=feat).json()["aoi"]
    assert aoi["geometry"]["coordinates"] == feat["geometry"]["coordinates"]    # what is loaded is what jobs save


def test_large_place_over_a_long_range_needs_confirmation(client):
    aoi = client.post("/api/aoi", json={"type": "Feature", "properties": {}, "geometry": POLY}).json()["aoi"]
    plan = client.post("/api/plan", json={"aoi": aoi, "start": "2015-01-01", "end": "2020-12-01", "every_months": 1}).json()
    assert plan["summary"]["to_build"] > 20 and plan["needs_confirmation"] is True


# --- phase 6: caching ---------------------------------------------------------------------------
LOOKUP = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": POLY}]}


@responses.activate
def test_boundary_miss_fetches_once_and_writes_cache_then_hit_is_offline(client, tmp_path):
    responses.get(GEOCODER + "/lookup", json=LOOKUP)
    first = client.get("/api/places/boundary/R1").json()
    assert len(responses.calls) == 1
    assert (places_dir() / "R1.geojson").is_file()
    assert client.get("/api/places/boundary/R1").json() == first
    assert len(responses.calls) == 1


@responses.activate
def test_deleting_the_cache_file_forces_a_refetch(client, tmp_path):
    responses.get(GEOCODER + "/lookup", json=LOOKUP)
    client.get("/api/places/boundary/R1")
    (places_dir() / "R1.geojson").unlink()
    client.get("/api/places/boundary/R1")
    assert len(responses.calls) == 2


@responses.activate
def test_cached_boundary_loads_with_geocoder_unreachable(client):
    responses.get(GEOCODER + "/lookup", json=LOOKUP)
    client.get("/api/places/boundary/R1")
    responses.replace(responses.GET, GEOCODER + "/lookup", body=requests.ConnectionError("down"))
    assert client.get("/api/places/boundary/R1").status_code == 200
    assert client.get("/api/places/boundary/R2").status_code == 503


@responses.activate
def test_repeated_search_within_ttl_makes_no_call_and_expires_after(client, monkeypatch):
    responses.get(GEOCODER + "/search", json=SEARCH)
    a = client.get("/api/places/search", params={"q": "Haifa"}).json()
    b = client.get("/api/places/search", params={"q": " haifa "}).json()
    assert a == b and len(responses.calls) == 1
    real = time.monotonic()
    monkeypatch.setattr(places.time, "monotonic", lambda: real + places.SEARCH_TTL_S + 1)
    client.get("/api/places/search", params={"q": "Haifa"})
    assert len(responses.calls) == 2


# --- phase 7: failure messages -------------------------------------------------------------------

OFFLINE = "Place search needs internet. Draw or upload the area instead."
BUSY = "Place search is busy. Try again in a minute."


@pytest.mark.parametrize("exc", [requests.Timeout("slow"), requests.ConnectionError("down")])
@responses.activate
def test_timeout_and_connection_error_are_the_offline_kind(client, exc):
    responses.get(GEOCODER + "/search", body=exc)
    with pytest.raises(places.PlacesError) as e:
        places.search("haifa")
    assert e.value.kind == "offline" and e.value.message == OFFLINE


@pytest.mark.parametrize("status", [429, 403])
@responses.activate
def test_429_and_403_are_the_busy_kind(client, status):
    responses.get(GEOCODER + "/search", status=status)
    with pytest.raises(places.PlacesError) as e:
        places.search("haifa")
    assert e.value.kind == "busy" and e.value.message == BUSY


@responses.activate
def test_other_upstream_errors_are_generic(client):
    responses.get(GEOCODER + "/search", status=500)
    with pytest.raises(places.PlacesError) as e:
        places.search("haifa")
    assert e.value.kind == "upstream" and e.value.message.startswith("Place search failed")


@pytest.mark.parametrize("path,url", [("/api/places/search?q=x", "/search"), ("/api/places/boundary/R5", "/lookup")])
@pytest.mark.parametrize("kind,detail", [("timeout", OFFLINE), ("429", BUSY), ("500", "Place search failed")])
@responses.activate
def test_both_endpoints_return_503_with_the_right_detail(client, path, url, kind, detail):
    if kind == "timeout":
        responses.get(GEOCODER + url, body=requests.Timeout("slow"))
    else:
        responses.get(GEOCODER + url, status=int(kind))
    r = client.get(path)
    assert r.status_code == 503 and r.json()["detail"].startswith(detail.rstrip("."))
    assert client.get("/api/health").json()["ok"] is True


def test_geocoder_calls_give_up_after_about_ten_seconds():
    assert places.TIMEOUT_S <= 10


def _write_mask(land_boxes, cover=(30.0, 10.0, 40.0, 40.0)):
    """Publish a tiny land mask, in the format scripts/build_land_mask.py writes, to the ``land`` kind."""
    import duckdb
    from shapely.geometry import box as _box
    con = duckdb.connect()
    con.execute("CREATE TABLE t (wkb BLOB, minx DOUBLE, miny DOUBLE, maxx DOUBLE, maxy DOUBLE)")
    for b in land_boxes:
        con.execute("INSERT INTO t VALUES (?, ?, ?, ?, ?)", [_box(*b).wkb, *b])
    with land_mask_path().write() as staged:
        con.execute(f"COPY t TO '{staged}' (FORMAT parquet)")
    land_mask_extent_path().write_json({"bbox": list(cover)})


def _area(geom):
    from shapely.geometry import shape
    return shape(geom).area


def test_clip_to_land_removes_sea(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    _write_mask([(34.0, 31.0, 35.0, 32.0)])
    sea_and_land = {"type": "Polygon", "coordinates": [[[33.0, 31.2], [34.5, 31.2], [34.5, 31.8], [33.0, 31.8], [33.0, 31.2]]]}
    out = places.clip_to_land(sea_and_land)
    assert _area(out) == pytest.approx(0.5 * 0.6)          # only the 34.0-34.5 land strip is left


def test_land_mask_read_back_from_s3(tmp_path, monkeypatch):
    """The mask lives under the ``land`` kind, so an S3-backed ``land`` clips the same way."""
    pytest.importorskip("duckdb")
    boto3 = pytest.importorskip("boto3")
    import yaml
    from moto import mock_aws
    from landcover.storage import KINDS, STORAGE_ENV
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="land-bucket")
        cfg = {"backends": {"s3": {"type": "s3", "bucket": "land-bucket", "prefix": "p"}, "local": {"type": "local", "root": "local"}},
               "artifacts": {**{k: "local" for k in KINDS}, "land": "s3"}, "cache_root": "cache"}
        (tmp_path / "s3.yaml").write_text(yaml.safe_dump(cfg))
        monkeypatch.setenv(STORAGE_ENV, str(tmp_path / "s3.yaml"))
        _write_mask([(34.0, 31.0, 35.0, 32.0)])
        assert land_mask_path().local_path() is None
        sea_and_land = {"type": "Polygon", "coordinates": [[[33.0, 31.2], [34.5, 31.2], [34.5, 31.8], [33.0, 31.8], [33.0, 31.2]]]}
        assert _area(places.clip_to_land(sea_and_land)) == pytest.approx(0.5 * 0.6)


def test_clip_keeps_outline_when_all_sea_or_outside_coverage(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    _write_mask([(34.0, 31.0, 35.0, 32.0)])
    sea = {"type": "Polygon", "coordinates": [[[32.0, 31.2], [33.0, 31.2], [33.0, 31.8], [32.0, 31.8], [32.0, 31.2]]]}
    assert places.clip_to_land(sea) == sea
    europe = {"type": "Polygon", "coordinates": [[[5.0, 45.0], [6.0, 45.0], [6.0, 46.0], [5.0, 46.0], [5.0, 45.0]]]}
    assert places.clip_to_land(europe) == europe
    straddle = {"type": "Polygon", "coordinates": [[[39.0, 31.2], [41.0, 31.2], [41.0, 31.8], [39.0, 31.8], [39.0, 31.2]]]}
    assert places.clip_to_land(straddle) == straddle       # no land in the covered part: left alone
    straddle_land = {"type": "Polygon", "coordinates": [[[34.5, 31.2], [41.0, 31.2], [41.0, 31.8], [34.5, 31.8], [34.5, 31.2]]]}
    out = places.clip_to_land(straddle_land)               # land cut inside coverage, uncovered part (40-41) kept
    assert _area(out) == pytest.approx(0.5 * 0.6 + 1.0 * 0.6)


def test_clip_switch_and_missing_mask(tmp_path, monkeypatch):
    poly = {"type": "Polygon", "coordinates": [[[33.0, 31.2], [34.5, 31.2], [34.5, 31.8], [33.0, 31.8], [33.0, 31.2]]]}
    assert places.clip_to_land(poly) == poly
    pytest.importorskip("duckdb")
    _write_mask([(34.0, 31.0, 35.0, 32.0)])
    monkeypatch.setenv("LANDCOVER_CLIP_SEA", "0")
    assert places.clip_to_land(poly) == poly


@responses.activate
def test_boundary_is_clipped_and_cached_separately(client, tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    _write_mask([(35.25, 32.0, 36.0, 33.0)])
    responses.get(GEOCODER + "/lookup", json={"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": POLY}]})
    r = client.get("/api/places/boundary/R1473946").json()
    assert _area(r["geometry"]) == pytest.approx(0.05 * 0.1, rel=1e-3)   # 35.25-35.3 of 35.2-35.3
    again = client.get("/api/places/boundary/R1473946").json()
    assert again == r and len(responses.calls) == 1                       # second call served from cache
    raw = places.cache_dir() / "R1473946.geojson"
    assert raw.exists() and (places.cache_dir() / "R1473946.land.geojson").exists()


@responses.activate
def test_named_place_nodes_are_kept_as_point_only(client):
    node = {"osm_type": "node", "osm_id": 9, "category": "place", "addresstype": "city", "name": "Damascus",
            "boundingbox": ["33.5", "33.5", "36.3", "36.3"]}
    responses.get(GEOCODER + "/search", json=[node, {**node, "osm_id": 10, "category": "amenity"}])
    cands = client.get("/api/places/search", params={"q": "Damascus"}).json()["candidates"]
    assert [(c["osm_ref"], c["point"]) for c in cands] == [("N9", True)]


@responses.activate
def test_point_place_uses_the_boundary_around_it(client):
    responses.get(GEOCODER + "/lookup", match=[responses.matchers.query_param_matcher({"osm_ids": "N9", "format": "jsonv2", "namedetails": "1"})],
                  json=[{"lat": "33.5", "lon": "36.3", "name": "Damascus"}])
    small = {"osm_type": "relation", "osm_id": 1, "name": "Old City of Damascus", "boundingbox": ["33.5", "33.6", "36.2", "36.3"]}
    big = {"osm_type": "relation", "osm_id": 2, "name": "Damascus Governorate", "boundingbox": ["33.0", "34.0", "36.0", "37.0"], "namedetails": {"name:en": "Damascus Governorate"}}
    responses.get(GEOCODER + "/reverse", json=small)
    responses.get(GEOCODER + "/reverse", json=big)
    responses.get(GEOCODER + "/lookup", json={"features": [{"geometry": POLY}]})
    f = client.get("/api/places/boundary/N9").json()
    assert f["geometry"]["type"] == "Polygon"
    assert f["properties"] == {"osm_ref": "N9", "via": "R2", "via_name": "Damascus Governorate", "name_match": True}


@responses.activate
def test_point_place_with_no_enclosing_boundary_is_404(client):
    responses.get(GEOCODER + "/lookup", json=[{"lat": "1", "lon": "2", "name": "X"}])
    responses.get(GEOCODER + "/reverse", json={"error": "Unable to geocode"})
    r = client.get("/api/places/boundary/N9")
    assert r.status_code == 404 and "Draw the area" in r.json()["detail"]


@responses.activate
def test_natural_point_is_kept_and_arabic_retry_finds_the_outline(client):
    hill = {"osm_type": "node", "osm_id": 7, "category": "natural", "type": "hill", "boundingbox": ["33.3", "33.3", "35.4", "35.4"],
            "name": "Ali Taher", "namedetails": {"name": "Ali Taher", "name:ar": "علي الطاهر"}}
    responses.get(GEOCODER + "/search", json=[hill])
    responses.get(GEOCODER + "/search", json=[_item(8, names={"name": "علي الطاهر"}, addresstype="boundary", address={})])
    c = client.get("/api/places/search", params={"q": "Ali al-Taher"}).json()["candidates"]
    assert [(x["osm_ref"], x["point"]) for x in c] == [("N7", True), ("R8", False)]
    assert "%D8%B9%D9%84%D9%8A" in responses.calls[1].request.url
