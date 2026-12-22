import json
from datetime import date

import pytest
from shapely.geometry import box, shape
from pyproj import Transformer

from landcover import aoi as A
from landcover.aoi import (AoiError, GridTile, build_plan, geodesic_area_m2, month_plan, parse_aoi,
                           parse_single_polygon, select_tiles)


def poly(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


# ---- single polygon (statistics clip) --------------------------------------------------------

def feat(geom, **props):
    return {"type": "Feature", "properties": props, "geometry": geom}


def test_single_polygon_accepts_bare_feature_collection_and_multipolygon():
    g = poly(35, 31, 35.1, 31.1)
    for obj in (g, feat(g), {"type": "FeatureCollection", "features": [feat(g)]}):
        sp = parse_single_polygon(obj, "field.geojson")
        assert sp.geometry.geom_type == "Polygon" and sp.geometry.area == pytest.approx(0.01)
    holey = {"type": "Polygon", "coordinates": [poly(35, 31, 35.4, 31.4)["coordinates"][0],
                                                poly(35.1, 31.1, 35.2, 31.2)["coordinates"][0]]}
    multi = {"type": "MultiPolygon", "coordinates": [holey["coordinates"], poly(36, 31, 36.1, 31.1)["coordinates"]]}
    sp = parse_single_polygon(multi, "islands.geojson")
    assert sp.geometry.geom_type == "MultiPolygon" and sp.geometry.area == pytest.approx(0.16 - 0.01 + 0.01)


def test_single_polygon_rejects_two_or_more_polygon_features():
    fc = {"type": "FeatureCollection", "features": [feat(poly(35, 31, 35.1, 31.1)), feat(poly(36, 31, 36.1, 31.1)),
                                                    feat(poly(37, 31, 37.1, 31.1))]}
    with pytest.raises(AoiError, match="this file has 3 polygons; load one"):
        parse_single_polygon(fc, "many.geojson")


def test_single_polygon_with_no_polygon_is_a_clear_error():
    with pytest.raises(AoiError, match="no polygon"):
        parse_single_polygon({"type": "Point", "coordinates": [35, 31]}, "pt.geojson")


def test_single_polygon_ignores_points_and_lines_with_a_warning():
    fc = {"type": "FeatureCollection", "features": [
        feat(poly(35, 31, 35.1, 31.1)), feat({"type": "Point", "coordinates": [35, 31]}),
        feat({"type": "LineString", "coordinates": [[35, 31], [36, 32]]})]}
    sp = parse_single_polygon(fc, "mixed.geojson")
    assert sp.geometry.area == pytest.approx(0.01)
    assert len(sp.warnings) == 1 and "Point" in sp.warnings[0] and "LineString" in sp.warnings[0]


def test_single_polygon_honours_legacy_crs_and_rejects_unlabelled_projected_coordinates():
    t = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
    x0, y0 = t.transform(35.0, 31.0)
    x1, y1 = t.transform(35.1, 31.1)
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32636"}}
    sp = parse_single_polygon({**poly(x0, y0, x1, y1), "crs": crs}, "utm.geojson")
    assert sp.geometry.bounds == pytest.approx((35.0, 31.0, 35.1, 31.1), abs=5e-3)
    with pytest.raises(AoiError, match="crs"):
        parse_single_polygon(poly(x0, y0, x1, y1), "utm.geojson")


def test_single_polygon_repairs_a_self_intersecting_polygon_with_a_warning():
    bow = {"type": "Polygon", "coordinates": [[[35 + x, 31 + y] for x, y in [[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]]}
    sp = parse_single_polygon(bow, "bow.geojson")
    assert sp.geometry.is_valid and sp.geometry.area > 0
    assert any("repaired" in w for w in sp.warnings)


def test_single_polygon_name_is_the_feature_name_else_the_file_name():
    g = poly(35, 31, 35.1, 31.1)
    assert parse_single_polygon(feat(g, name="North field"), "f.geojson").name == "North field"
    assert parse_single_polygon(feat(g), "f.geojson").name == "f.geojson"
    assert parse_single_polygon(g, "f.geojson").name == "f.geojson"
    assert parse_single_polygon(feat(g, name="  "), "f.geojson").name == "f.geojson"


def test_geodesic_area_matches_the_spherical_rectangle_formula():
    import math
    R = 6371008.8   # mean earth radius; the ellipsoid differs by < 0.5 %
    expected = R * R * math.radians(0.1) * (math.sin(math.radians(31.1)) - math.sin(math.radians(31.0)))
    assert geodesic_area_m2(box(35, 31, 35.1, 31.1)) == pytest.approx(expected, rel=5e-3)


def test_geodesic_area_subtracts_holes_and_sums_parts():
    whole = geodesic_area_m2(box(35, 31, 35.4, 31.4))
    hole = geodesic_area_m2(box(35.1, 31.1, 35.2, 31.2))
    island = geodesic_area_m2(box(36, 31, 36.1, 31.1))
    holey = shape({"type": "Polygon", "coordinates": [poly(35, 31, 35.4, 31.4)["coordinates"][0],
                                                      poly(35.1, 31.1, 35.2, 31.2)["coordinates"][0]]})
    assert geodesic_area_m2(holey) == pytest.approx(whole - hole, rel=1e-6)
    assert geodesic_area_m2(holey.union(box(36, 31, 36.1, 31.1))) == pytest.approx(whole - hole + island, rel=1e-6)


# ---- parsing ---------------------------------------------------------------------------------

def test_accepts_feature_collection_feature_and_bare_geometry():
    g = poly(35, 31, 35.1, 31.1)
    shapes = [
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": g}]},
        {"type": "Feature", "properties": {}, "geometry": g},
        g,
    ]
    areas = [parse_aoi(s).geometry.area for s in shapes]
    assert areas[0] == pytest.approx(0.01) and len(set(areas)) == 1


def test_polygons_are_unioned():
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": poly(35, 31, 35.2, 31.2)},
        {"type": "Feature", "geometry": poly(35.1, 31.1, 35.3, 31.3)},
        {"type": "Feature", "geometry": poly(36, 31, 36.1, 31.1)}]}
    a = parse_aoi(fc)
    assert a.geometry.geom_type == "MultiPolygon"
    assert a.geometry.area == pytest.approx(0.04 + 0.04 - 0.01 + 0.01)


def test_points_and_lines_warn():
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": poly(35, 31, 35.1, 31.1)},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [35, 31]}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[35, 31], [36, 32]]}},
        {"type": "Feature", "geometry": None}]}
    a = parse_aoi(fc)
    assert len(a.warnings) == 1 and "Point" in a.warnings[0] and "LineString" in a.warnings[0]


def test_geometry_collection_polygons_are_used():
    gc = {"type": "GeometryCollection", "geometries": [poly(35, 31, 35.1, 31.1),
                                                       {"type": "Point", "coordinates": [0, 0]}]}
    a = parse_aoi(gc)
    assert a.geometry.area == pytest.approx(0.01) and a.warnings


@pytest.mark.parametrize("obj", [
    {"type": "Point", "coordinates": [35, 31]},
    {"type": "FeatureCollection", "features": []},
    {"type": "Feature", "geometry": None},
])
def test_no_polygon_is_an_error(obj):
    with pytest.raises(AoiError, match="no polygon"):
        parse_aoi(obj)


def test_unknown_type_is_an_error():
    with pytest.raises(AoiError):
        parse_aoi({"type": "Nonsense"})


def test_legacy_crs_declaration_is_reprojected():
    t = Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
    x0, y0 = t.transform(35.0, 31.0)
    x1, y1 = t.transform(35.1, 31.1)
    fc = {"type": "FeatureCollection",
          "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32636"}},
          "features": [{"type": "Feature", "geometry": poly(x0, y0, x1, y1)}]}
    b = parse_aoi(fc).geometry.bounds
    assert b == pytest.approx((35.0, 31.0, 35.1, 31.1), abs=5e-3)  # a UTM box is not a lon/lat box


def test_crs84_and_epsg4326_declarations_are_plain_lonlat():
    for name in ("urn:ogc:def:crs:OGC:1.3:CRS84", "EPSG:4326", "urn:ogc:def:crs:EPSG::4326"):
        g = {**poly(35, 31, 35.1, 31.1), "crs": {"type": "name", "properties": {"name": name}}}
        assert parse_aoi(g).geometry.bounds == pytest.approx((35, 31, 35.1, 31.1))


def test_projected_coordinates_without_crs_are_rejected():
    with pytest.raises(AoiError, match="crs"):
        parse_aoi(poly(700000, 3400000, 710000, 3410000))


def test_invalid_self_intersecting_polygon_is_repaired():
    bow = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    assert parse_aoi({**bow, "coordinates": [[[35 + x, 31 + y] for x, y in bow["coordinates"][0]]]}).geometry.area > 0


def test_load_aoi_reports_bad_json(tmp_path):
    p = tmp_path / "bad.geojson"
    p.write_text("{not json")
    with pytest.raises(AoiError, match="not valid JSON"):
        A.load_aoi(p)


# ---- dates -----------------------------------------------------------------------------------

TODAY = date(2026, 1, 15)
NOW = date(2026, 11, 1)


def ym(ms):
    return [(m.year, m.month) for m in ms]


def test_winter_range_spans_years():
    ms = month_plan("2025-02-03", 1, start="2024-11-15", today=date(2026, 1, 1))
    assert ym(ms) == [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]
    assert A.months_by_year(ms) == {2024: [11, 12], 2025: [1, 2]}


def test_single_month_plan():
    assert ym(month_plan("2024-03", 1, start="2024-03", today=date(2026, 1, 1))) == [(2024, 3)]


def test_yearly_from_default_start_to_2026_10():
    ms = month_plan("2026-10", 12, today=NOW)
    assert ym(ms) == [(y, 1) for y in range(2020, 2027)] and len(ms) == 7


def test_every_six_months_from_default_start():
    ms = month_plan("2026-10", 6, today=NOW)
    assert len(ms) == 14 and ym(ms)[:3] == [(2020, 1), (2020, 7), (2021, 1)] and ym(ms)[-1] == (2026, 7)


def test_monthly_from_default_start():
    ms = month_plan("2026-10", 1, today=NOW)
    assert len(ms) == 82 and ym(ms)[0] == (2020, 1) and ym(ms)[-1] == (2026, 10)


def test_default_start_defined_once_in_core():
    assert A.DEFAULT_START == "2020-01"
    assert month_plan("2020-03", 1, today=NOW) == month_plan("2020-03", 1, start=A.DEFAULT_START, today=NOW)


def test_end_month_on_schedule_is_included_off_schedule_is_cut():
    assert ym(month_plan("2022-07", 6, today=NOW)) == [(2020, 1), (2020, 7), (2021, 1), (2021, 7), (2022, 1), (2022, 7)]
    assert ym(month_plan("2022-06", 6, today=NOW))[-1] == (2022, 1)


def test_end_before_first_sample_is_an_empty_plan():
    assert month_plan("2019-12", 1, today=NOW) == []
    assert month_plan("2020-02", 12, start="2020-03", today=NOW) == []


def test_full_dates_round_to_their_month():
    assert ym(month_plan("2024-05-31", 1, start="2024-04-30", today=NOW)) == [(2024, 4), (2024, 5)]


@pytest.mark.parametrize("bad", [0, 2, 3, 13, -1, "6", None, True])
def test_invalid_every_months_lists_allowed_values(bad):
    with pytest.raises(AoiError, match="1, 6, 12"):
        month_plan("2024-06", bad, start="2024-01")


def test_bad_date_format():
    with pytest.raises(AoiError):
        month_plan("May 2024")
    with pytest.raises(AoiError):
        month_plan("2024-14-01")
    with pytest.raises(AoiError):
        month_plan("2024-06", start="2024-13")


def test_future_months_flagged():
    ms = month_plan("2025-02", 1, start="2024-11", today=date(2024, 12, 20))
    assert [m.future for m in ms] == [False, False, True, True]


def test_current_month_is_allowed_and_future_end_is_flagged():
    ms = month_plan("2026-03", 1, start="2025-12", today=TODAY)
    assert [m.future for m in ms] == [False, False, True, True]
    assert ym(month_plan("2026-01-31", 1, start="2025-12", today=TODAY)) == [(2025, 12), (2026, 1)]


# ---- tile selection (synthetic grid) -----------------------------------------------------------

def grid():
    """Three 1x1 degree tiles in a row with 0.2 overlap, plus one in another zone."""
    return (
        GridTile("36AAA", 32636, box(35.0, 31.0, 36.0, 32.0)),
        GridTile("36AAB", 32636, box(35.8, 31.0, 36.8, 32.0)),
        GridTile("36AAC", 32636, box(36.6, 31.0, 37.6, 32.0)),
        GridTile("37AAA", 32637, box(36.5, 31.0, 38.0, 32.0)),
    )


def test_minimal_cover_and_redundant_reported_separately():
    # spans AAA..AAB fully; AAB alone does not cover 35.0-35.5, AAA alone not 36.3-36.5
    sel = select_tiles(box(35.2, 31.2, 36.5, 31.8), grid())
    assert [t.name for t in sel.selected] == ["36AAA", "36AAB"]
    assert [t.name for t in sel.redundant] == []
    # in the overlap strip only: one tile suffices, the other is redundant
    sel = select_tiles(box(35.85, 31.2, 35.95, 31.8), grid())
    assert len(sel.selected) == 1 and len(sel.redundant) == 1
    assert sel.selected[0].name == "36AAA"  # alphabetical tie-break


def test_edge_contact_is_not_intersecting():
    sel = select_tiles(box(34.0, 31.2, 35.0, 31.8), grid())  # touches AAA's west edge only
    assert sel.selected == [] and sel.uncovered_fraction == 1.0


def test_prefers_target_zone_tiles_among_equal_covers():
    area = box(36.7, 31.2, 36.9, 31.8)  # covered by AAB(...36.8)? no: AAC and 37AAA both cover; AAB partly
    sel = select_tiles(area, grid(), target=32637)
    assert [t.name for t in sel.selected] == ["37AAA"]
    sel = select_tiles(area, grid(), target=32636)
    assert [t.name for t in sel.selected] == ["36AAC"]


def test_selected_tiles_cover_the_area():
    area = box(35.1, 31.1, 37.4, 31.9)
    sel = select_tiles(area, grid(), target=32636)
    from shapely.ops import unary_union
    assert unary_union([t.geometry for t in sel.selected]).contains(area)
    assert [t.name for t in sel.selected] == ["36AAA", "36AAB", "36AAC"]


def test_greedy_path_covers(monkeypatch):
    monkeypatch.setattr(A, "EXACT_COVER_MAX_TILES", 0)
    area = box(35.1, 31.1, 37.4, 31.9)
    sel = select_tiles(area, grid(), target=32636)
    from shapely.ops import unary_union
    assert unary_union([t.geometry for t in sel.selected]).contains(area)


def test_target_epsg_from_centroid():
    assert A.target_epsg(box(35, 31, 35.4, 31.3)) == 32636
    assert A.target_epsg(box(41, 25, 41.4, 25.3)) == 32637
    assert A.target_epsg(box(41, -5, 41.4, -4)) == 32737


# ---- plan ---------------------------------------------------------------------------------------

def test_plan_lists_tiles_months_status_and_projection():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 36.5, 31.8)})
    cached = {("36AAA", 2024, 11), ("36AAB", 2025, 1)}
    plan = build_plan(aoi, "2025-02-20", 1, start="2024-11-10", name="My area/1", today=date(2025, 2, 10),
                      grid=grid(), is_cached=lambda t, y, m: (t, y, m) in cached)
    assert plan["name"] == "My_area_1"
    assert plan["projection"] == {"epsg": 32636, "resolution_m": 10}
    assert [t["tile"] for t in plan["tiles"]["selected"]] == ["36AAA", "36AAB"]
    assert plan["months_by_year"] == {"2024": [11, 12], "2025": [1, 2]}
    st = {(c["tile"], c["year"], c["month"]): c["status"] for c in plan["composites"]}
    assert len(st) == 8
    assert st[("36AAA", 2024, 11)] == "cached" and st[("36AAB", 2025, 1)] == "cached"
    assert st[("36AAA", 2024, 12)] == "to_download"
    assert st[("36AAA", 2025, 2)] == "to_download"
    assert plan["summary"] == {"composites": 8, "cached": 2, "to_build": 6, "future": 0}
    assert plan["summary_text"] == "8 composites, 2 cached, 6 to build"
    json.dumps(plan)  # serialisable


def test_plan_future_months_are_flagged_not_counted():
    aoi = parse_aoi(poly(35.2, 31.2, 35.5, 31.5))
    plan = build_plan(aoi, "2025-03", 1, start="2025-01", today=date(2025, 2, 10), grid=grid(),
                      is_cached=lambda *a: False)
    assert plan["summary"]["future"] == 1 and plan["summary"]["composites"] == 2
    assert any("future" in w for w in plan["warnings"])
    assert [m["future"] for m in plan["months"]] == [False, False, True]


def test_plan_carries_upload_warnings_and_outside_grid_warning():
    aoi = parse_aoi({"type": "GeometryCollection", "geometries": [
        poly(35.2, 31.2, 35.5, 31.5), {"type": "Point", "coordinates": [1, 1]}]})
    plan = build_plan(aoi, "2024-01", 1, start="2024-01", grid=grid(), is_cached=lambda *a: True)
    assert any("ignored" in w for w in plan["warnings"])
    far = parse_aoi(poly(35.2, 31.2, 35.5, 33.5))  # extends beyond the synthetic grid
    plan = build_plan(far, "2024-01", 1, start="2024-01", grid=grid(), is_cached=lambda *a: True)
    assert any("outside the tile grid" in w for w in plan["warnings"])


def test_safe_name():
    assert A.safe_name("  Wadi Rum / north ") == "Wadi_Rum_north"
    with pytest.raises(AoiError):
        A.safe_name("///")


def test_default_cache_check_uses_composite_path(tmp_path, monkeypatch):
    from landcover.paths import composite_path
    p = composite_path("36AAA", 2024, 11)
    p.write_text("x")
    aoi = parse_aoi(poly(35.2, 31.2, 35.5, 31.5))
    plan = build_plan(aoi, "2024-12", 1, start="2024-11", today=date(2025, 1, 1), grid=grid())
    st = {(c["tile"], c["month"]): c["status"] for c in plan["composites"]}
    assert st[("36AAA", 11)] == "cached" and st[("36AAA", 12)] == "to_download"


def test_default_cache_check_lists_each_tile_once(monkeypatch):
    from landcover.storage.ref import Ref
    calls = []
    real_list = Ref.list
    monkeypatch.setattr(Ref, "list", lambda self, *a, **k: calls.append(self.key) or real_list(self, *a, **k))
    monkeypatch.setattr(Ref, "stat", lambda self: pytest.fail("per-composite lookup"))
    aoi = parse_aoi(poly(35.2, 31.2, 35.5, 31.5))
    plan = build_plan(aoi, "2024-12", 1, start="2024-01", today=date(2025, 1, 1), grid=grid())
    assert len(calls) == len({c["tile"] for c in plan["composites"]}) == len(set(calls))


# ---- the committed grid -------------------------------------------------------------------------

def test_committed_grid_is_limited_to_bbox_and_has_tile_and_epsg():
    data = json.loads(A.GRID_PATH.read_text(encoding="utf-8"))
    assert data["bbox"] == [32.0, 12.0, 60.0, 38.0]
    names = set()
    for f in data["features"]:
        p = f["properties"]
        assert A.TILE_RE.match(p["tile"]) if hasattr(A, "TILE_RE") else len(p["tile"]) == 5
        assert 32601 <= p["epsg"] <= 32660
        b = shape(f["geometry"]).bounds
        assert b[2] >= 32 and b[0] <= 60 and b[3] >= 12 and b[1] <= 38  # intersects the bbox
        assert p["tile"] not in names
        names.add(p["tile"])
    assert {"36RUV", "36SXA", "40RCN", "39SWS", "37SDB"} <= names


def test_grid_generation_removes_sea_but_keeps_tiny_land_overlap(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shapely.geometry import mapping

    from scripts.make_tile_grid import prune_grid

    mask = tmp_path / "land.parquet"
    pq.write_table(pa.table({"wkb": [box(1, 0, 1.99, 0.001).wkb]}), mask)
    sidecar = mask.with_suffix(".json")
    sidecar.write_text(json.dumps({"bbox": [0, 0, 3, 1]}), encoding="utf-8")
    features = [
        {"properties": {"tile": name}, "geometry": mapping(box(x, 0, x + 1, 1))}
        for x, name in enumerate(("touches shore", "coastal", "offshore"))
    ]
    assert prune_grid({"features": features}, mask)["features"] == [features[1]]

    sidecar.write_text(json.dumps({"bbox": [0, 0, 2.5, 1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover tile offshore"):
        prune_grid({"features": features}, mask)


def test_grid_generation_drops_redundant_tiles_without_losing_land(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shapely.geometry import mapping

    from scripts.make_tile_grid import prune_grid

    mask = tmp_path / "land.parquet"
    pq.write_table(pa.table({"wkb": [box(0, 0, 4, 1).wkb]}), mask)
    mask.with_suffix(".json").write_text(json.dumps({"bbox": [0, 0, 4, 1]}), encoding="utf-8")
    features = [
        {"properties": {"tile": name}, "geometry": mapping(box(left, 0, right, 1))}
        for name, left, right in [("west", 0, 2), ("east", 2, 4), ("center", 1, 3), ("east-copy", 2, 4)]
    ]
    assert prune_grid({"features": features}, mask)["features"] == [features[0], features[3]]


def test_real_grid_finds_known_tile_and_straddling_area():
    t = Transformer.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    lon, lat = t.transform(500000, 3450000)  # middle of a 36R tile column
    sel = select_tiles(box(lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01))
    assert len(sel.selected) == 1 and sel.selected[0].name.startswith("36R")
    # area across the 36/37 zone boundary (36E): one tile covers it, the neighbour is redundant
    sel = select_tiles(box(35.9, 31.0, 36.1, 31.2))
    assert len(sel.selected) == 1 and sel.selected[0].epsg == 32637  # centroid at 36.0E -> zone 37
    assert [t.epsg for t in sel.redundant] == [32636]


# ---- cadence in build_plan -------------------------------------------------------------------

def test_build_plan_records_cadence_start_end_and_months():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 36.5, 31.8)})
    cached = {("36AAA", 2024, 1)}
    plan = build_plan(aoi, "2025-02-20", 6, start="2024-01-09", today=date(2025, 3, 1), grid=grid(),
                      is_cached=lambda t, y, m: (t, y, m) in cached)
    assert (plan["every_months"], plan["start"], plan["end"]) == (6, "2024-01", "2025-02")
    assert "months_mode" not in plan
    assert [(m["year"], m["month"]) for m in plan["months"]] == [(2024, 1), (2024, 7), (2025, 1)]
    assert plan["months_by_year"] == {"2024": [1, 7], "2025": [1]}
    assert plan["summary"] == {"composites": 6, "cached": 1, "to_build": 5, "future": 0}


def test_build_plan_defaults_to_2020_start_and_monthly():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 35.5, 31.5)})
    plan = build_plan(aoi, "2020-04", today=NOW, grid=grid(), is_cached=lambda *a: False)
    assert (plan["every_months"], plan["start"], plan["end"]) == (1, "2020-01", "2020-04")
    assert len(plan["months"]) == 4


def test_build_plan_end_before_first_sample_explains_itself():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 35.5, 31.5)})
    plan = build_plan(aoi, "2019-06", 12, today=NOW, grid=grid(), is_cached=lambda *a: False)
    assert plan["months"] == [] and plan["summary"]["composites"] == 0
    assert any("before the first sample" in w for w in plan["warnings"])


def test_build_plan_rejects_bad_cadence():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 35.5, 31.5)})
    with pytest.raises(AoiError, match="1, 6, 12"):
        build_plan(aoi, "2024-06", 3, grid=grid())


# --------------------------------------------------------------------------- geometry_id

def _square(coords):
    return {"type": "Polygon", "coordinates": [coords]}


SQ = [[33.5, 31.5], [33.6, 31.5], [33.6, 31.6], [33.5, 31.6], [33.5, 31.5]]


def test_geometry_id_ignores_ring_direction_and_start_vertex():
    base = A.geometry_id(parse_aoi(_square(SQ)).geometry)
    reversed_ = A.geometry_id(parse_aoi(_square(SQ[::-1])).geometry)
    rotated = A.geometry_id(shape(_square(SQ[1:] + [SQ[1]])))  # same ring, other start vertex, no parse_aoi
    assert base == reversed_ == rotated and len(base) == 16


def test_geometry_id_changes_when_a_vertex_moves():
    moved = [[33.5, 31.5], [33.6, 31.5], [33.6, 31.6001], [33.5, 31.6], [33.5, 31.5]]
    assert A.geometry_id(parse_aoi(_square(moved)).geometry) != A.geometry_id(parse_aoi(_square(SQ)).geometry)


def test_geometry_id_ignores_the_area_name():
    named = {"type": "Feature", "properties": {"name": "field A"}, "geometry": _square(SQ)}
    other = {"type": "Feature", "properties": {"name": "field B"}, "geometry": _square(SQ)}
    assert A.geometry_id(parse_aoi(named).geometry) == A.geometry_id(parse_aoi(other).geometry)
