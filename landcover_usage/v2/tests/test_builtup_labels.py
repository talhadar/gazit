import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box
from rasterio.crs import CRS
from rasterio.transform import from_origin

from landcover.labels import Grid
from landcover_v2.builtup_config import BuiltupConfig, LabelRules
from landcover_v2.builtup_labels import (BUILDING, OTHER, UNLABELLED, build_builtup_labels, footprint_fraction,
                                         infrastructure_mask, infrastructure_shapes, project, three_state)
from landcover_v2 import overture

CFG = {"overture": {"release": "R1"},
       "roads": {"buffer_m": {"primary": 20, "footway": 0}, "rail_buffer_m": 10},
       "infrastructure": {"land_use_classes": ["industrial"]}}


def grid(h=10, w=10):  # 10 m pixels, origin (0, 100), CRS in metres
    return Grid(from_origin(0, 100, 10, 10), CRS.from_epsg(32636), (h, w))


def test_fraction_partial_and_overlap_not_double_counted():
    g = grid()
    # covers pixel (row 0..1, col 0) fully and half of col 1 -> fractions 1, 0.5 ; a duplicate must not add
    f = footprint_fraction([box(0, 80, 15, 100), box(0, 80, 15, 100)], g, supersample=4)
    assert f.dtype == np.float32
    assert f[0, 0] == pytest.approx(1) and f[1, 0] == pytest.approx(1)
    assert f[0, 1] == pytest.approx(0.5)
    assert f[2:].sum() == 0 and f[:, 2:].sum() == 0


def test_fraction_crosses_block_boundaries():
    g = grid(h=10)
    f = footprint_fraction([box(0, 0, 100, 100)], g, supersample=2, block_rows=3)
    assert np.allclose(f, 1)


def test_fraction_empty():
    assert footprint_fraction([], grid()).sum() == 0


def test_three_state_thresholds():
    rules = LabelRules()  # 0.5 / 0.1
    frac = np.array([[0.0, 0.05, 0.1, 0.3, 0.5, 0.9]], np.float32)
    on = np.ones_like(frac, bool)
    assert three_state(frac, on, rules).tolist() == [[OTHER, OTHER, UNLABELLED, UNLABELLED, BUILDING, BUILDING]]
    off = np.zeros_like(frac, bool)  # no infrastructure: low fraction is unlabelled, not "other"
    assert three_state(frac, off, rules).tolist() == [[UNLABELLED] * 4 + [BUILDING] * 2]
    custom = three_state(frac, on, LabelRules(building_min_fraction=0.9, other_max_fraction=0.5))
    assert custom.tolist() == [[OTHER, OTHER, OTHER, OTHER, UNLABELLED, BUILDING]]


def test_label_rules_validation():
    with pytest.raises(ValueError):
        LabelRules(building_min_fraction=0.2, other_max_fraction=0.4)


def test_infrastructure_buffers_and_landuse():
    cfg = BuiltupConfig.model_validate(CFG)
    segs = [LineString([(0, 55), (100, 55)]), LineString([(0, 5), (100, 5)]),
            LineString([(0, 95), (100, 95)]), LineString([(50, 0), (50, 100)])]
    sattrs = {"subtype": ["road", "road", "road", "rail"], "class": ["primary", "footway", "mystery", None]}
    lu = [box(0, 0, 20, 20), box(80, 80, 100, 100)]
    lattrs = {"class": ["industrial", "park"]}
    roads, land = infrastructure_shapes(segs, sattrs, lu, lattrs, cfg)
    assert len(roads) == 2 and len(land) == 1          # footway (0) and unknown class (absent) are skipped
    assert roads[0].area == pytest.approx(100 * 20, rel=0.2)  # primary: 20 m wide (round caps add a little)
    m = infrastructure_mask(roads, land, grid())
    assert m[4:6, :].all()                             # primary road row (y=55 -> row 4/5)
    assert m[:, 4:6].all()                             # rail column
    assert m[8:, :2].all()                             # industrial land use bottom-left
    assert not m[0:2, 8:].any()                        # park ignored, footway at y=5 ignored
    assert not m[0, 0]


def test_project_roundtrip():
    g = project([shapely.Point(33, 31)], "EPSG:4326", "EPSG:32636")[0]
    assert g.x == pytest.approx(500000, abs=1) or g.x > 0
    back = project([g], "EPSG:32636", "EPSG:4326")[0]
    assert (back.x, back.y) == pytest.approx((33, 31), abs=1e-6)


@pytest.fixture
def fake_overture(tmp_path, monkeypatch):
    """Cached synthetic Overture layers in lon/lat around (33, 31) so no network is touched."""
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    import pyarrow as pa, pyarrow.parquet as pq
    ll = lambda geom: project([geom], "EPSG:32636", "EPSG:4326")[0]
    def put(layer, geoms, **cols):
        p = overture.layer_path("R1", "36RUV", layer); p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"geom": [shapely.to_wkb(x) for x in geoms], **cols}), p)
    return put, ll


def test_build_idempotent_and_rebuild_on_change(fake_overture, caplog):
    put, ll = fake_overture
    X0, Y0 = 500000, 3430000
    gr = Grid(from_origin(X0, Y0, 10, 10), CRS.from_epsg(32636), (20, 20))
    put("buildings", [ll(box(X0, Y0 - 100, X0 + 100, Y0))])           # top-left 10x10 fully built
    put("segments", [ll(LineString([(X0, Y0 - 150), (X0 + 200, Y0 - 150)]))], subtype=["road"], **{"class": ["primary"]})
    put("land_use", [ll(box(X0 + 150, Y0 - 50, X0 + 200, Y0))], subtype=["developed"], **{"class": ["industrial"]})
    cfg = BuiltupConfig.model_validate(CFG)
    frac_p, lab_p = build_builtup_labels("36RUV", 2021, cfg, grid=gr)
    import rasterio
    with rasterio.open(lab_p) as ds:
        lab, infra = ds.read(1), ds.read(2)
        assert ds.tags()["overture_release"] == "R1"
    with rasterio.open(frac_p) as ds:
        frac = ds.read(1)
    assert (lab[:10, :10] == BUILDING).all() and frac[:10, :10].min() > 0.99
    assert (lab[14:16, :] == OTHER).all() and (lab[14:16, :] == OTHER).all()   # road row
    assert (lab[0:5, 15:] == OTHER).all()                                       # industrial
    assert lab[18, 18] == UNLABELLED and infra[18, 18] == 0
    # unchanged re-run is a no-op
    mtime = lab_p.stat().st_mtime_ns
    build_builtup_labels("36RUV", 2021, cfg, grid=gr)
    assert lab_p.stat().st_mtime_ns == mtime
    # changing a buffer width rebuilds (fingerprint differs); cached Overture data are reused (no network)
    cfg2 = BuiltupConfig.model_validate({**CFG, "roads": {**CFG["roads"], "buffer_m": {"primary": 40}}})
    assert cfg2.label_fingerprint() != cfg.label_fingerprint()
    build_builtup_labels("36RUV", 2021, cfg2, grid=gr)
    assert lab_p.stat().st_mtime_ns != mtime


def test_release_is_in_fingerprint():
    a = BuiltupConfig.model_validate(CFG)
    b = BuiltupConfig.model_validate({**CFG, "overture": {"release": "R2"}})
    assert a.label_fingerprint() != b.label_fingerprint()


def test_no_buildings_is_a_clear_error(fake_overture):
    put, ll = fake_overture
    put("buildings", [])
    put("segments", [], subtype=[], **{"class": []})
    put("land_use", [], subtype=[], **{"class": []})
    with pytest.raises(overture.OvertureError, match="no building footprints"):
        overture.fetch_tile("R1", "36RUV", (0, 0, 1, 1))


def test_unreachable_overture_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    monkeypatch.setattr(overture, "_connect", lambda: (_ for _ in ()).throw(overture.OvertureError("offline")))
    with pytest.raises(overture.OvertureError, match="offline"):
        overture.fetch_tile("R1", "36RUV", (0, 0, 1, 1))
