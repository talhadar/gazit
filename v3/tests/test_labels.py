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
from landcover_v3.labels import (build_labels, buffer_lines, compose_labels, footprint_fraction,
                                 other_human_made_geoms)
from landcover_v3.osm import OsmError
from landcover_v3.paths import building_fraction_path, label_path
from landcover_v3.raster import Grid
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
    train, _ = compose_labels(frac(0, 0.49, 0.5, 1.0, 0, 0, 0), frac(0, 0, 0, 0, 0.49, 0.5, 1.0), cfg)
    assert train.tolist() == [[255, 255, 2, 2, 255, 3, 3]]


def test_infrastructure_share_excludes_the_part_under_a_building():
    # with a stricter building threshold (0.9) a pixel can hold 0.6 building and 0.7 infrastructure:
    # only 0.4 is free of building, below 0.5, so it is mixed rather than other_human_made
    cfg = make_cfg(); cfg = Config.model_validate({**cfg.model_dump(mode="json"), "labels": {"building_min_fraction": 0.9}})
    train, score = compose_labels(frac(0.6, 0.2), frac(0.7, 0.7), cfg)
    assert train.tolist() == [[255, 3]] and score.tolist() == [[2, 3]]


def test_building_wins_over_other_human_made():
    train, score = compose_labels(frac(0.6, 0.0), frac(1.0, 1.0), make_cfg())
    assert train.tolist() == [[2, 3]] and score.tolist() == [[2, 3]]


def test_mixed_pixels_not_trained_but_scored_by_majority():
    # b / o shares: building 0.4 + road 0.3 -> building holds most; building 0.1 + road 0.48 -> road;
    # 0.2 building only -> uncovered holds most (nothing to score yet); 0.45 + 0.45 tie -> building
    b, o = frac(0.4, 0.1, 0.2, 0.45, 0.0), frac(0.3, 0.48, 0.0, 0.45, 0.0)
    train, score = compose_labels(b, o, make_cfg())
    assert train.tolist() == [[255] * 5]
    assert score.tolist() == [[2, 3, 255, 2, 255]]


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

    def cb(request):
        filt = dict(p.split("=") for p in request.body.split("&"))["filter"]
        if filt.startswith("building"):
            feats = [_building_in_grid(g)]
        elif filt.startswith("highway"):
            feats = [road]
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


@responses.activate
def test_build_labels_writes_rasters_and_rebuilds_on_fingerprint_change():
    g = _geo_grid()
    _route(g)
    cfg = make_cfg()
    frac_p, lab_p = build_labels("36RUV", cfg, grid=g, session=requests.Session())
    with rasterio.open(local(lab_p)) as ds:
        lab, score = ds.read(1), ds.read(2)
        assert ds.tags()["inputs_hash"] == cfg.label_fingerprint()
        assert ds.descriptions == ("label", "label_score")
    with rasterio.open(local(frac_p)) as ds:
        frac = ds.read(1)
    assert lab[5:8, 5:8].min() == 2 and (lab == 2).sum() == 9
    # the road along row 12 (6 m service road, half a pixel wide) is mixed: untrained; the area polygon covers
    # pixels 14..16 (9); a second area polygon covers pixels 4..8 (25) but the building's 9 keep code 2: 9 + 16
    assert (lab == 3).sum() == 25 and lab[14:17, 14:17].min() == 3
    assert set(np.unique(lab)) == {2, 3, 255}
    assert (lab[11:13] == 255).all() and set(np.unique(score[11:13])) <= {3, 255}
    assert np.allclose(frac[5:8, 5:8], 1) and frac.sum() == pytest.approx(9, abs=0.2)

    # same config: nothing is rebuilt, nothing fetched
    n = len(responses.calls)
    mtime = local(lab_p).stat().st_mtime_ns
    build_labels("36RUV", cfg, grid=g)
    assert len(responses.calls) == n and local(lab_p).stat().st_mtime_ns == mtime


@responses.activate
@pytest.mark.parametrize("change", [{"osm": {"snapshot": "2020-07-01"}},
                                    {"osm": {"building": {"exclude_values": ["no"]}}},
                                    {"labels": {"building_min_fraction": 0.7}},
                                    {"labels": {"other_human_made_min_fraction": 0.7}},
                                    {"osm": {"other_human_made": {"rail_width": 8}}},
                                    {"osm": {"other_human_made": {"road_widths": {"motorway": 20}}}},
                                    {"osm": {"other_human_made": {"area_exclude": {"landuse": ["residential"]}}}},
                                    {"osm": {"other_human_made": {"areas": {"landuse": ["industrial"]}}}}])
def test_fingerprint_changes_trigger_a_rebuild(change):
    g = _geo_grid()
    _route(g)
    base = make_cfg()
    build_labels("36RUV", base, grid=g)
    data = base.model_dump(mode="json")
    for sec, upd in change.items():
        for k, v in upd.items():
            data[sec][k] = {**data[sec][k], **v} if isinstance(v, dict) and k in data[sec] else v
    other = Config.model_validate(data)
    assert other.label_fingerprint() != base.label_fingerprint()
    mtime = local(label_path("36RUV", 2021)).stat().st_mtime_ns
    build_labels("36RUV", other, grid=g)
    assert local(label_path("36RUV", 2021)).stat().st_mtime_ns != mtime
    with rasterio.open(local(label_path("36RUV", 2021))) as ds:
        assert ds.tags()["inputs_hash"] == other.label_fingerprint()


def test_unchanged_by_fetch_settings():
    a, b = make_cfg(), make_cfg(split=3, retries=5, timeout_s=10)
    assert a.label_fingerprint() == b.label_fingerprint()


@responses.activate
def test_unreachable_api_writes_no_label_raster():
    responses.post(URL, body=requests.ConnectionError("down"))
    with pytest.raises(OsmError):
        build_labels("36RUV", make_cfg(), grid=_geo_grid())
    assert not label_path("36RUV", 2021).exists() and not building_fraction_path("36RUV", 2021).exists()
