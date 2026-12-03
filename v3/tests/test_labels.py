import numpy as np
import pytest
import rasterio
import requests
import responses
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from landcover_v3.config import Config
from landcover_v3.labels import build_labels, building_label, footprint_fraction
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


def test_building_label_threshold():
    cfg = make_cfg()
    lab = building_label(np.array([[0, 0.49, 0.5, 1.0]], np.float32), cfg)
    assert lab.tolist() == [[255, 255, 2, 2]]


def _poly_feature(lon, lat, d):
    ring = [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
    return {"type": "Feature", "properties": {"@osmId": "way/1"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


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
    responses.post(URL, json=collection(_building_in_grid(g)))
    cfg = make_cfg()
    frac_p, lab_p = build_labels("36RUV", cfg, grid=g, session=requests.Session())
    with rasterio.open(local(lab_p)) as ds:
        lab = ds.read(1)
        assert ds.tags()["inputs_hash"] == cfg.label_fingerprint()
    with rasterio.open(local(frac_p)) as ds:
        frac = ds.read(1)
    assert lab[5:8, 5:8].min() == 2 and (lab == 2).sum() == 9 and set(np.unique(lab)) == {2, 255}
    assert np.allclose(frac[5:8, 5:8], 1) and frac.sum() == pytest.approx(9, abs=0.2)

    # same config: nothing is rebuilt, nothing fetched
    n = len(responses.calls)
    mtime = local(lab_p).stat().st_mtime_ns
    build_labels("36RUV", cfg, grid=g)
    assert len(responses.calls) == n and local(lab_p).stat().st_mtime_ns == mtime


@responses.activate
@pytest.mark.parametrize("change", [{"osm": {"snapshot": "2020-07-01"}},
                                    {"osm": {"building": {"exclude_values": ["no"]}}},
                                    {"labels": {"building_min_fraction": 0.7}}])
def test_fingerprint_changes_trigger_a_rebuild(change):
    g = _geo_grid()
    responses.post(URL, json=collection(_building_in_grid(g)))
    base = make_cfg()
    build_labels("36RUV", base, grid=g)
    data = base.model_dump(mode="json")
    for sec, upd in change.items():
        data[sec].update(upd)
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
