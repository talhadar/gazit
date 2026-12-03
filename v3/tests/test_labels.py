import json

import numpy as np
import pytest
import rasterio
import requests
import responses
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from landcover_v3.config import Config
from landcover_v3.labels import (build_labels, buffer_lines, compose_labels, compose_month, footprint_fraction,
                                 other_human_made_geoms, static_fingerprint, water_masks)
from landcover_v3.osm import OsmError
from landcover_v3.paths import building_fraction_path, label_path, osm_water_fraction_path, water_share_path
from landcover_v3.raster import Grid, write_cog
from conftest import URL, collection, local, make_cfg

CRS_UTM = CRS.from_epsg(32636)


def grid(h=10, w=10):  # 10 m pixels, origin (0, 100)
    return Grid(from_origin(0, 100, 10, 10), CRS_UTM, (h, w))


def test_fraction_partial_and_overlap_not_double_counted():
    f = footprint_fraction([box(0, 80, 15, 100), box(0, 80, 15, 100)], grid(), supersample=4)
    assert f.dtype == np.float32
    assert f[0, 0] == pytest.approx(1) and f[1, 0] == pytest.approx(1) and f[0, 1] == pytest.approx(0.5)
    assert f[2:].sum() == 0 and f[:, 2:].sum() == 0


def test_fraction_crosses_block_boundaries_and_empty():
    assert np.allclose(footprint_fraction([box(0, 0, 100, 100)], grid(), supersample=2, block_rows=3), 1)
    assert footprint_fraction([], grid()).sum() == 0


def frac(*v):
    return np.array([v], np.float32)


def test_building_threshold_and_ohm_threshold():
    cfg = make_cfg()
    train, _ = compose_labels(frac(0, 0.49, 0.5, 1.0, 0, 0, 0), frac(0, 0, 0, 0, 0.49, 0.5, 1.0), frac(*[0] * 7), cfg)
    assert train.tolist() == [[4, 255, 2, 2, 255, 3, 3]]   # (nothing at all is other)


def test_infrastructure_share_excludes_the_part_under_a_building():
    # with a stricter building threshold (0.9) a pixel can hold 0.6 building and 0.7 infrastructure:
    # only 0.4 is free of building, below 0.5, so it is mixed rather than other_human_made
    cfg = make_cfg(); cfg = Config.model_validate({**cfg.model_dump(mode="json"), "labels": {"building_min_fraction": 0.9}})
    train, score = compose_labels(frac(0.6, 0.2), frac(0.7, 0.7), frac(0, 0), cfg)
    assert train.tolist() == [[255, 3]] and score.tolist() == [[2, 3]]


def test_building_wins_over_other_human_made():
    train, score = compose_labels(frac(0.6, 0.0), frac(1.0, 1.0), frac(0, 0), make_cfg())
    assert train.tolist() == [[2, 3]] and score.tolist() == [[2, 3]]


def test_mixed_pixels_not_trained_but_scored_by_majority():
    # b / o shares: building 0.4 + road 0.3 -> building holds most; building 0.1 + road 0.48 -> road;
    # 0.2 building only -> uncovered holds most: scored other; 0.45 + 0.45 tie -> building; nothing at all -> other
    b, o = frac(0.4, 0.1, 0.2, 0.45, 0.0), frac(0.3, 0.48, 0.0, 0.45, 0.0)
    train, score = compose_labels(b, o, np.zeros_like(b), make_cfg())
    assert train.tolist() == [[255, 255, 255, 255, 4]]
    assert score.tolist() == [[2, 3, 4, 2, 4]]


def test_buffer_lines_width():
    from shapely.geometry import LineString
    (g,) = buffer_lines([LineString([(0, 0), (100, 0)])], [12])
    assert g.bounds[1] == pytest.approx(-6) and g.bounds[3] == pytest.approx(6)
    f = footprint_fraction([g], grid(h=12), supersample=4)  # grid rows cover y 100..-20; the road spans y -6..6
    assert f.sum() == pytest.approx(12, abs=2.5)  # 2.5 m sub-pixels quantise the width


def _line(hw, coords=((33.0, 31.0), (33.001, 31.0))):
    return {"type": "Feature", "properties": {"@osmId": "way/1", "highway": hw},
            "geometry": {"type": "LineString", "coordinates": [list(c) for c in coords]}}


def test_road_width_by_class_and_ignored_paths():
    cfg = make_cfg()
    osm = {"roads": [_line("motorway"), _line("service"), _line("footway"), _line("track")], "rail": [], "areas": []}
    geoms = other_human_made_geoms(osm, cfg, CRS_UTM)
    assert len(geoms) == 2  # footway / track are not in the width table
    widths = sorted(round(g.bounds[3] - g.bounds[1]) for g in geoms)
    assert widths == [4, 20]


def test_rail_buffered_and_area_polygons_kept_lines_in_areas_dropped():
    cfg = make_cfg()
    rail = {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[33.0, 31.0], [33.001, 31.0]]}}
    area = _poly_feature(34.0, 31.0, 0.001)
    stray = _line("motorway")  # a line returned by the areas query: ignored
    geoms = other_human_made_geoms({"roads": [], "rail": [rail], "areas": [area, stray]}, cfg, CRS_UTM)
    assert len(geoms) == 2
    rail_g = min(geoms, key=lambda g: g.area)
    assert rail_g.bounds[3] - rail_g.bounds[1] == pytest.approx(6, abs=0.1)


def test_excluded_tags_are_in_the_filter_and_never_included():
    t = make_cfg().osm.other_human_made
    f = t.areas_filter()
    assert "not (landuse in (residential, military, cemetery) or aeroway=aerodrome or military=* or leisure=pitch)" in f
    for incl in ("landuse in (industrial", "aeroway in (runway, taxiway, apron)", "amenity=parking", "plant:source=solar",
                 "man_made=works", "power in (plant, substation)"):
        assert incl in f
    assert "residential" not in {v for vs in t.areas.values() for v in vs}
    assert "footway" not in t.road_widths and "track" not in t.road_widths and "path" not in t.road_widths
    assert "highway in (" in t.roads_filter() and "geometry:line" in t.roads_filter()


def _poly_feature(lon, lat, d):
    ring = [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
    return {"type": "Feature", "properties": {"@osmId": "way/1"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _lonlat(g, c, r):
    from pyproj import Transformer
    return list(Transformer.from_crs(CRS_UTM, "EPSG:4326", always_xy=True).transform(500000 + c * 10, 3500000 - r * 10))


def _route(g):
    """Answer each ohsome query by its filter: building, a service road, and an infrastructure polygon."""
    def ring(c0, r0, c1, r1):
        return [_lonlat(g, c, r) for c, r in [(c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0)]]
    road = {"type": "Feature", "properties": {"@osmId": "way/2", "highway": "service"},
            "geometry": {"type": "LineString", "coordinates": [_lonlat(g, 0, 12), _lonlat(g, 20, 12)]}}
    area = {"type": "Feature", "properties": {"@osmId": "way/3"},
            "geometry": {"type": "Polygon", "coordinates": [ring(14, 14, 17, 17)]}}
    over = {"type": "Feature", "properties": {"@osmId": "way/4"},  # covers the building and more
            "geometry": {"type": "Polygon", "coordinates": [ring(4, 4, 9, 9)]}}

    lake = {"type": "Feature", "properties": {"@osmId": "way/5", "natural": "water"},
            "geometry": {"type": "Polygon", "coordinates": [ring(0, 0, 4, 4)]}}

    field = {"type": "Feature", "properties": {"@osmId": "way/6", "landuse": "farmland"},
             "geometry": {"type": "Polygon", "coordinates": [ring(2, 2, 20, 20)]}}
    meadow = {"type": "Feature", "properties": {"@osmId": "way/7", "landuse": "meadow"},
              "geometry": {"type": "Polygon", "coordinates": [ring(0, 17, 2, 20)]}}

    def cb(request):
        filt = dict(p.split("=") for p in request.body.split("&"))["filter"]
        if filt.startswith("landuse"):  # farmland: a big field over the building, road and infrastructure, plus meadow
            feats = [field, meadow]
        elif filt.startswith("building"):
            feats = [_building_in_grid(g)]
        elif filt.startswith("highway"):
            feats = [road]
        elif "natural" in filt:
            feats = [lake]
        elif filt.startswith("%28landuse") or "geometry%3Apolygon" in filt:
            feats = [area, over]
        else:
            feats = []
        return 200, {}, json.dumps(collection(*feats))
    responses.add_callback(responses.POST, URL, callback=cb)


def _geo_grid():
    """A small grid whose footprint we can place by lon/lat: UTM 36N, central meridian 33E."""
    return Grid(from_origin(500000, 3500000, 10, 10), CRS_UTM, (20, 20))


def _building_in_grid(g):
    from pyproj import Transformer
    tr = Transformer.from_crs(CRS_UTM, "EPSG:4326", always_xy=True)
    # a 3x3-pixel building aligned to pixel edges, starting at pixel (5, 5)
    ring = [tr.transform(500000 + c * 10, 3500000 - r * 10) for c, r in [(5, 5), (8, 5), (8, 8), (5, 8), (5, 5)]]
    return {"type": "Feature", "properties": {"@osmId": "way/9"},
            "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}}


def _land(*boxes, cover=(30.0, 10.0, 40.0, 40.0)):
    """Publish a tiny land mask (parquet of land boxes) to the ``land`` kind."""
    import duckdb
    from landcover.paths import land_mask_extent_path, land_mask_path
    con = duckdb.connect()
    con.execute("CREATE TABLE t (wkb BLOB, minx DOUBLE, miny DOUBLE, maxx DOUBLE, maxy DOUBLE)")
    for b in boxes:
        con.execute("INSERT INTO t VALUES (?, ?, ?, ?, ?)", [box(*b).wkb, *b])
    with land_mask_path().write() as staged:
        con.execute(f"COPY t TO '{staged}' (FORMAT parquet)")
    land_mask_extent_path().write_json({"bbox": list(cover)})


def _land_cols(g, c0, c1):
    """Land covering tile columns c0..c1 (all rows, with a margin): lon/lat box."""
    return (_lonlat(g, c0, 0)[0], 31.0, _lonlat(g, c1, 0)[0], 32.0)


def _sidecar(g, month, share, tile="36RUV", year=2021, fp="scene-set-1"):
    """An SCL water-share sidecar: ``share`` is a scalar or an (H, W) array."""
    arr = np.broadcast_to(np.asarray(share, np.float32), g.shape).copy()
    write_cog(water_share_path(tile, year, month), arr, g, ["water_share"], dtype="float32", tags={"inputs_hash": fp})


def _lab(tile, month, band=1):
    with rasterio.open(local(label_path(tile, 2021, month))) as ds:
        return ds.read(band)


@responses.activate
def test_build_labels_writes_rasters_and_rebuilds_on_fingerprint_change():
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 6, 0.0)
    cfg = make_cfg()
    assert build_labels("36RUV", cfg, months=[6], grid=g, session=requests.Session()) == {6: "built"}
    with rasterio.open(local(label_path("36RUV", 2021, 6))) as ds:
        lab, score = ds.read(1), ds.read(2)
        assert ds.tags()["inputs_hash"] and ds.descriptions == ("label", "label_score")
    with rasterio.open(local(building_fraction_path("36RUV", 2021))) as ds:
        frac = ds.read(1)
        assert ds.tags()["inputs_hash"] == static_fingerprint(cfg)
    assert lab[5:8, 5:8].min() == 2 and (lab == 2).sum() == 9
    # the road along row 12 (6 m service road, half a pixel wide) is mixed: untrained; the area polygon covers
    # pixels 14..16 (9); a second area polygon covers pixels 4..8 (25) but the building's 9 keep code 2: 9 + 16.
    # The lake (pixels 0..3) is OSM water but SCL says dry (0.0): the sources disagree, so it is left out.
    assert (lab == 3).sum() == 25 and lab[14:17, 14:17].min() == 3
    # the field (pixels 2..19) is agricultural everywhere the building, infrastructure, road and sick lake leave room;
    # the meadow at rows 17..19, cols 0..1 never is
    assert lab[18, 10] == 1 and lab[3, 10] == 1 and (lab[5:8, 5:8] == 2).all() and (lab[17:20, :2] == 4).all()
    assert set(np.unique(lab)) == {1, 2, 3, 4, 255} and (lab[:4, :4] == 255).all()
    # the road straddles rows 11/12 with 0.3 of each pixel: below the threshold, so the farmland majority (0.7) wins there
    assert set(np.unique(lab[11:13, 10:])) == {1} and set(np.unique(score[11:13, 10:])) == {1}
    assert np.allclose(frac[5:8, 5:8], 1) and frac.sum() == pytest.approx(9, abs=0.2)

    # same config: nothing is rebuilt, nothing fetched
    n = len(responses.calls)
    mtime = local(label_path("36RUV", 2021, 6)).stat().st_mtime_ns
    assert build_labels("36RUV", cfg, months=[6], grid=g) == {6: "skipped"}
    assert len(responses.calls) == n and local(label_path("36RUV", 2021, 6)).stat().st_mtime_ns == mtime


@responses.activate
def test_water_differs_between_months_where_scl_does_and_sea_comes_from_land_polygons():
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 10))            # land: columns < 10; columns 10..19 are sea
    wet = np.zeros(g.shape, np.float32)
    wet[:, 10:] = 1.0                       # the sea shows as water in SCL
    wet[:4, :4] = 1.0                       # so does the (intermittent) reservoir
    _sidecar(g, 1, wet)                     # wet month
    _sidecar(g, 7, 0.0)                     # dry month: reservoir empty, sea still sea in OSM but SCL says no water
    _sidecar(g, 8, np.where(wet > 0, 0.3, 0.0))   # in between: neither water nor not-water
    cfg = make_cfg()
    assert build_labels("36RUV", cfg, months=[1, 7, 8], grid=g) == {1: "built", 7: "built", 8: "built"}
    w1, w7, w8 = (_lab("36RUV", m) for m in (1, 7, 8))
    assert (w1[:, 10:] == 0).all()          # coastal: sea labelled water from the land polygons
    assert (w1[:4, :4] == 0).all() and (w1 == 0).sum() == 200 + 16
    assert (w7 == 0).sum() == 0 and (w7[:, 10:] == 255).all() and (w7[:4, :4] == 255).all()   # left out, not "other"
    assert (w8 == 0).sum() == 0 and (w8[:, 10:] == 255).all()
    assert w1[5:8, 5:8].min() == 2 and w7[5:8, 5:8].min() == 2     # land features unaffected
    with rasterio.open(local(osm_water_fraction_path("36RUV", 2021))) as ds:
        wf = ds.read(1)
    assert wf[:, 10:].min() == 1 and wf[:4, :4].min() == 1 and wf[5:, :10].max() == 0


@responses.activate
def test_missing_sidecar_month_is_reported_and_one_month_rebuilds_alone():
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 3, 0.0)
    cfg = make_cfg()
    assert build_labels("36RUV", cfg, months=[3, 4], grid=g) == {3: "built", 4: "no_sidecar"}
    assert not label_path("36RUV", 2021, 4).exists()
    m3 = local(label_path("36RUV", 2021, 3)).stat().st_mtime_ns
    _sidecar(g, 4, 0.0)
    assert build_labels("36RUV", cfg, months=[3, 4], grid=g) == {3: "skipped", 4: "built"}
    _sidecar(g, 4, 0.0, fp="scene-set-2")       # that month's scenes changed
    assert build_labels("36RUV", cfg, months=[3, 4], grid=g) == {3: "skipped", 4: "built"}
    assert local(label_path("36RUV", 2021, 3)).stat().st_mtime_ns == m3


@responses.activate
def test_tile_outside_land_mask_coverage_refuses_to_label_sea():
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25), cover=(10.0, 10.0, 20.0, 20.0))
    _sidecar(g, 6, 0.0)
    with pytest.raises(FileNotFoundError, match="land mask"):
        build_labels("36RUV", make_cfg(), months=[6], grid=g)
    assert not label_path("36RUV", 2021, 6).exists()


def f32(*v):
    return np.array([v], np.float32)


def test_water_agreement_disagreement_and_thresholds():
    cfg = make_cfg()
    nan = np.nan
    #           osm water share:  1     1     1     1    0.4    0     0     0     0     1
    #           scl share:        0.9   0.5   0.3   0.0  0.9    0.0   0.1   0.2   nan   nan
    osm = f32(1, 1, 1, 1, 0.4, 0, 0, 0, 0, 1)
    scl = f32(0.9, 0.5, 0.3, 0.0, 0.9, 0.0, 0.1, 0.2, nan, nan)
    water, dry = water_masks(osm, scl, cfg)
    assert water.tolist() == [[True, True, False, False, False, False, False, False, False, False]]
    assert dry.tolist() == [[False, False, False, False, False, True, True, False, False, False]]
    assert not (water & dry).any()


def test_scl_thresholds_are_config_and_in_the_fingerprint():
    base = make_cfg()
    data = base.model_dump(mode="json")
    for k, v in (("scl_water_min", 0.6), ("scl_not_water_max", 0.2), ("water_min_fraction", 0.7)):
        other = Config.model_validate({**data, "labels": {**data["labels"], k: v}})
        assert other.label_fingerprint() != base.label_fingerprint(), k
    strict = Config.model_validate({**data, "labels": {**data["labels"], "scl_water_min": 0.8}})
    w, _ = water_masks(f32(1), f32(0.6), strict)
    assert not w.any() and water_masks(f32(1), f32(0.6), base)[0].all()
    with pytest.raises(ValueError):
        Config.model_validate({**data, "labels": {**data["labels"], "scl_not_water_max": 0.5}})  # not below scl_water_min


def test_overlap_order_water_first_then_building_then_other_human_made():
    cfg = make_cfg()
    b, o = f32(1, 1, 0, 1, 0), f32(1, 0, 1, 1, 0)
    w = f32(1, 1, 0, 0, 0)                    # OSM water under the first two (e.g. a pier or a bridge)
    scl = f32(1, 1, 0, 0, 0)
    train, score = compose_month(b, o, f32(0, 0, 0, 0, 0), w, scl, cfg)
    assert train.tolist() == [[0, 0, 3, 2, 4]] and score.tolist() == [[0, 0, 3, 2, 4]]
    # a building on a pixel where the sources disagree about water is left out, not labelled building
    train, _ = compose_month(f32(1), f32(0), f32(0), f32(1), f32(0.0), cfg)
    assert train.tolist() == [[255]]
    train, _ = compose_month(f32(1), f32(0), f32(0), f32(0), f32(0.3), cfg)
    assert train.tolist() == [[255]]


def test_scl_nan_leaves_pixel_out():
    train, score = compose_month(f32(1), f32(0), f32(0), f32(0), f32(np.nan), make_cfg())
    assert train.tolist() == [[255]] and score.tolist() == [[255]]


@responses.activate
@pytest.mark.parametrize("change", [{"osm": {"snapshot": "2020-07-01"}},
                                    {"osm": {"building": {"exclude_values": ["no"]}}},
                                    {"labels": {"building_min_fraction": 0.7}},
                                    {"labels": {"other_human_made_min_fraction": 0.7}},
                                    {"labels": {"agricultural_min_fraction": 0.7}},
                                    {"osm": {"agricultural": {"landuse": ["farmland", "orchard"]}}},
                                    {"labels": {"scl_water_min": 0.7}},
                                    {"labels": {"scl_not_water_max": 0.05}},
                                    {"osm": {"water": {"tags": {"natural": ["water"]}}}},
                                    {"osm": {"other_human_made": {"rail_width": 8}}},
                                    {"osm": {"other_human_made": {"road_widths": {"motorway": 20}}}},
                                    {"osm": {"other_human_made": {"area_exclude": {"landuse": ["residential"]}}}},
                                    {"osm": {"other_human_made": {"areas": {"landuse": ["industrial"]}}}}])
def test_fingerprint_changes_trigger_a_rebuild(change):
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 6, 0.0)
    base = make_cfg()
    build_labels("36RUV", base, months=[6], grid=g)
    data = base.model_dump(mode="json")
    for sec, upd in change.items():
        for k, v in upd.items():
            data[sec][k] = {**data[sec][k], **v} if isinstance(v, dict) and k in data[sec] else v
    other = Config.model_validate(data)
    assert other.label_fingerprint() != base.label_fingerprint()
    lp = local(label_path("36RUV", 2021, 6))
    mtime = lp.stat().st_mtime_ns
    assert build_labels("36RUV", other, months=[6], grid=g) == {6: "built"}
    assert lp.stat().st_mtime_ns != mtime


def test_unchanged_by_fetch_settings():
    a, b = make_cfg(), make_cfg(split=3, retries=5, timeout_s=10)
    assert a.label_fingerprint() == b.label_fingerprint()


@responses.activate
def test_unreachable_api_writes_no_label_raster():
    responses.post(URL, body=requests.ConnectionError("down"))
    g = _geo_grid()
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 6, 0.0)
    with pytest.raises(OsmError):
        build_labels("36RUV", make_cfg(), months=[6], grid=g)
    assert not label_path("36RUV", 2021, 6).exists() and not building_fraction_path("36RUV", 2021).exists()


@responses.activate
def test_rebuilt_land_mask_rebuilds_the_fractions():
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 6, 0.0)
    cfg = make_cfg()
    build_labels("36RUV", cfg, months=[6], grid=g)
    _land(_land_cols(g, -5, 25), cover=(29.0, 10.0, 40.0, 40.0))
    mt = local(osm_water_fraction_path("36RUV", 2021)).stat().st_mtime_ns
    assert build_labels("36RUV", cfg, months=[6], grid=g) == {6: "built"}
    assert local(osm_water_fraction_path("36RUV", 2021)).stat().st_mtime_ns != mt


def test_agricultural_tags_are_config_and_exclude_meadow_grass_farmyard():
    t = make_cfg().osm.agricultural
    assert t.ohsome_filter() == ("landuse in (farmland, orchard, vineyard, greenhouse_horticulture, plant_nursery, "
                                 "allotments) and geometry:polygon")
    assert not {"meadow", "grass", "farmyard"} & set(t.landuse)
    with pytest.raises(ValueError):
        Config.model_validate({**make_cfg().model_dump(mode="json"), "osm": {"snapshot": "2021-07-01", "agricultural": {"landuse": []}}})


def _feat(landuse, ring=((0, 0), (1, 0), (1, 1), (0, 1), (0, 0)), geom="Polygon"):
    return {"type": "Feature", "properties": {"landuse": landuse},
            "geometry": {"type": geom, "coordinates": [[list(p) for p in ring]]}}


def test_orchards_are_agricultural_and_excluded_values_never_are():
    from landcover_v3.labels import agricultural_geoms
    feats = [_feat(v) for v in ("farmland", "orchard", "vineyard", "meadow", "grass", "farmyard", "residential")]
    assert len(agricultural_geoms(feats, make_cfg(), "EPSG:4326")) == 3
    # the same answer with meadow added to the config does count it: the tag list is what decides
    cfg = Config.model_validate({**make_cfg().model_dump(mode="json"),
                                 "osm": {"snapshot": "2021-07-01", "agricultural": {"landuse": ["orchard"]}}})
    assert len(agricultural_geoms(feats, cfg, "EPSG:4326")) == 1
    train, _ = compose_labels(frac(0, 0), frac(0, 0), frac(1, 0.2), make_cfg())
    assert train.tolist() == [[1, 255]]


def test_agricultural_is_last_in_the_overlap_order():
    cfg = make_cfg()
    # farmland covers everything; building, road keep their code; a road crossing 0.3 of a field leaves 0.7 farmland
    train, score = compose_labels(frac(1, 0, 0, 0.3), frac(0, 1, 0.3, 0), frac(1, 1, 1, 1), cfg)
    assert train.tolist() == [[2, 3, 1, 1]] and score.tolist() == [[2, 3, 1, 1]]
    # building 0.4 leaves 0.6 farmland: agricultural. building 0.3 + road 0.3 leave 0.4: mixed, untrained, scored agricultural
    train, score = compose_labels(frac(0.4, 0.3), frac(0, 0.3), frac(1, 1), cfg)
    assert train.tolist() == [[1, 255]] and score.tolist() == [[1, 1]]
    # farmland share is what is left after roads: road 0.6 -> road; road 0.45 leaves 0.55 -> farmland
    train, _ = compose_labels(frac(0, 0), frac(0.6, 0.45), frac(1, 1), cfg)
    assert train.tolist() == [[3, 1]]
    # water still wins over farmland
    train, _ = compose_month(frac(0), frac(0), frac(1), frac(1), frac(1), cfg)
    assert train.tolist() == [[0]]


# ---- other (code 4) and the WorldCover / Esri check ----

def test_other_needs_no_osm_cover_and_no_check_flag():
    cfg = make_cfg()
    b, o, a = frac(0, 0, 0, 0), frac(0, 0, 0, 0), frac(0, 0, 0.3, 0)
    veto = np.array([[False, True, False, False]])
    train, score = compose_labels(b, o, a, cfg, veto)
    assert train.tolist() == [[4, 255, 255, 4]]                  # vetoed: left out; a sliver of farmland: mixed, left out
    assert score.tolist() == [[4, 255, 4, 4]]                    # the sliver is mostly uncovered: scored other, unless vetoed


def test_checks_never_create_a_positive_label_and_never_change_codes_0_to_3():
    cfg = make_cfg()
    b, o, a = frac(1, 0, 0, 0, 0), frac(0, 1, 0, 0, 0), frac(0, 0, 1, 0, 0)
    w, scl = frac(0, 0, 0, 1, 0), frac(0, 0, 0, 1, 0)
    for veto in (np.zeros((1, 5), bool), np.ones((1, 5), bool)):
        train, score = compose_month(b, o, a, w, scl, cfg, veto)
        assert train.tolist()[0][:4] == [2, 3, 1, 0] and score.tolist()[0][:4] == [2, 3, 1, 0]
    # an unmapped pixel the maps call cropland is not agricultural: it is left out
    train, _ = compose_month(frac(0), frac(0), frac(0), frac(0), frac(0), cfg, np.array([[True]]))
    assert train.tolist() == [[255]]


def test_other_only_where_water_sources_agree_dry():
    cfg = make_cfg()
    z = frac(0, 0, 0)
    train, _ = compose_month(z, z, z, frac(0, 0, 1), frac(0.0, 0.3, 0.0), cfg)
    assert train.tolist() == [[4, 255, 255]]     # in-between SCL share and OSM-water-but-SCL-dry are left out, not other


def test_check_codes_are_config_and_in_the_fingerprint():
    base = make_cfg()
    other = Config.model_validate({**base.model_dump(mode="json"), "labels": {"other_check": {"worldcover": [40], "esri": [5, 7]}}})
    assert other.label_fingerprint() != base.label_fingerprint()


def test_min_class_pixels_is_report_only_not_in_the_fingerprint():
    base = make_cfg()
    other = Config.model_validate({**base.model_dump(mode="json"), "labels": {"min_class_pixels": 5}})
    assert other.label_fingerprint() == base.label_fingerprint() and other.labels.min_class_pixels == 5


def test_check_masks_use_configured_codes():
    from landcover_v3.checks import check_masks
    codes = {"worldcover": np.array([[40, 50, 10, 0]], np.uint8), "esri": np.array([[5, 7, 2, 0]], np.uint8)}
    m = check_masks(codes, make_cfg())
    assert m.tolist() == [[[1, 1, 0, 0]], [[1, 1, 0, 0]]]
    codes["worldcover"][0, 2] = 30
    assert check_masks(codes, make_cfg()).sum() == 4


@responses.activate
def test_build_labels_writes_check_raster_and_vetoes_other(monkeypatch):
    import landcover_v3.labels as labels
    from landcover_v3.paths import other_check_path
    g = _geo_grid()
    _route(g)
    _land(_land_cols(g, -5, 25))
    _sidecar(g, 6, 0.0)
    wc = np.zeros(g.shape, np.uint8)
    wc[0:3, 15:19] = 40                      # cropland says WorldCover, over bare ground OSM does not map
    es = np.zeros(g.shape, np.uint8)
    es[0:2, 4:8] = 7                         # built area says Esri (over the sick lake, whatever OSM thinks)
    calls = []
    monkeypatch.setattr(labels, "read_check_codes", lambda t, gr, c: calls.append(t) or {"worldcover": wc, "esri": es})
    cfg = make_cfg()
    assert build_labels("36RUV", cfg, months=[6], grid=g, session=requests.Session()) == {6: "built"}
    lab = _lab("36RUV", 6)
    with rasterio.open(local(other_check_path("36RUV", 2021))) as ds:
        chk = ds.read()
        assert ds.descriptions == ("worldcover_check", "esri_check") and ds.tags()["inputs_hash"] == static_fingerprint(cfg)
    assert chk[0].sum() == 12 and chk[1].sum() == 8
    assert (lab == 4).sum() > 0 and (lab[0:3, 15:19] != 4).all()     # vetoed pixels never become other
    assert set(np.unique(lab[0:3, 15:19])) <= {1, 255}               # ...and the maps made no positive: only OSM farmland (1) or left out
    # same config: the check is not fetched again
    assert build_labels("36RUV", cfg, months=[6], grid=g) == {6: "skipped"} and calls == ["36RUV"]
