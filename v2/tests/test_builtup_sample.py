import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from landcover.config import load_config
from landcover.labels import Grid, _write
from landcover.paths import composite_path, label_codes_path
from landcover_v2.builtup_config import BareSoil, BuiltupConfig
from landcover_v2.builtup_labels import BUILDING, OTHER, UNLABELLED
from landcover_v2.builtup_sample import (bare_soil_like, build_sample_table, eligible_mask, sample_key,
                                         sample_tile, stage2_label)
from landcover_v2.paths import builtup_fraction_path, builtup_label_path

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "single.yaml")
BCFG = BuiltupConfig.model_validate({
    "overture": {"release": "R1"}, "roads": {"buffer_m": {"primary": 20}},
    "infrastructure": {"land_use_classes": ["industrial"]},
    "sampling": {"per_class_per_tile": 12000, "seed": 1},
    "features": {"groups": ["single_bands", "single_month"]}})
H, W = 40, 60


def test_eligible_needs_both_sources_human_made():
    codes = np.array([[[50, 50, 10, 50]], [[7, 2, 7, 7]]], np.uint8)  # (2, 1, 4): worldcover, esri
    assert eligible_mask(codes, CFG).tolist() == [[True, False, False, True]]
    codes[0, 0, 3] = 0  # unmapped / no-data code is not human_made
    assert eligible_mask(codes, CFG).tolist() == [[True, False, False, False]]


def test_bare_soil_thresholds_come_from_config():
    # B02, B03, B04, B08, B11 ; ndvi = (B08-B04)/(B08+B04), ndbi = (B11-B08)/(B11+B08)
    px = np.array([[1000, 1000, 2000], [1000, 1000, 2000], [1000, 1000, 1000], [1000, 2000, 1000],
                   [800, 3000, 1000]], np.int16)
    assert bare_soil_like(px, BareSoil()).tolist() == [True, False, True]  # last: ndvi=0 ndbi=0 -> bare
    assert bare_soil_like(px, BareSoil(ndvi_max=0.5, ndbi_max=0.6)).tolist() == [True, True, True]
    assert bare_soil_like(px, BareSoil(ndvi_max=-0.1)).tolist() == [False, False, False]
    zero = np.zeros((5, 1), np.int16)  # undefined indices are not bare soil
    assert not bare_soil_like(zero, BareSoil()).any()


def test_stage2_label_filters():
    lab = np.array([BUILDING, BUILDING, OTHER, OTHER, UNLABELLED], np.uint8)
    elig = np.array([True, True, True, False, True])
    bare = np.array([False, True, True, False, True])
    # eligible only; bare soil drops buildings but keeps "other" labels
    assert stage2_label(lab, elig, bare).tolist() == [BUILDING, UNLABELLED, OTHER, UNLABELLED, UNLABELLED]
    assert stage2_label(lab, elig, None).tolist() == [BUILDING, BUILDING, OTHER, UNLABELLED, UNLABELLED]


def test_config_sections_and_fingerprints():
    other = BuiltupConfig.model_validate({**BCFG.model_dump(), "bare_soil": {"ndvi_max": 0.3}})
    assert other.label_fingerprint() == BCFG.label_fingerprint()      # bare-soil change does not rebuild labels
    assert other.sample_fingerprint() != BCFG.sample_fingerprint()    # but does rebuild samples
    rel = BuiltupConfig.model_validate({**BCFG.model_dump(), "overture": {"release": "R2"}})
    assert rel.sample_fingerprint() != BCFG.sample_fingerprint()
    assert sample_key(other, CFG) != sample_key(BCFG, CFG)


@pytest.fixture
def tile(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("LANDCOVER_V2_SAMPLES", str(tmp_path / "samples"))
    t, y = "36RUV", 2021
    grid = Grid(from_origin(500000, 3500000, 10, 10), CRS.from_epsg(32636), (H, W))
    label = np.full((H, W), UNLABELLED, np.uint8)
    label[:20, :30] = BUILDING
    label[20:, :30] = OTHER
    frac = np.where(label == BUILDING, 0.8, np.where(label == OTHER, 0.0, 0.3)).astype(np.float32)
    wc = np.full((H, W), 50, np.uint8)
    wc[:, :5] = 10                                   # WorldCover disagrees -> ineligible
    esri = np.full((H, W), 7, np.uint8)
    esri[35:, :] = 2                                 # Esri disagrees -> ineligible
    _write(builtup_fraction_path(t, y), frac, grid, None, ["building_fraction"], dtype="float32")
    _write(builtup_label_path(t, y), np.stack([label, np.zeros_like(label)]), grid, None, ["label", "infrastructure"],
           tags={"inputs_hash": BCFG.label_fingerprint()})
    _write(label_codes_path(t, y), np.stack([wc, esri]), grid, None, ["worldcover", "esri"])
    img = np.zeros((7, H, W), np.int16)
    img[:5] = 1000
    img[3] = 2000                                    # NIR high -> ndvi 0.33, not bare
    img[4] = 1000
    img[3, :5, :] = 1000                             # rows 0-4: ndvi 0, ndbi 0 -> bare-soil-like
    img[3, :5, :] = 1000
    for m in range(1, 13):
        p = composite_path(t, y, m)
        p.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(p, "w", driver="GTiff", height=H, width=W, count=7, dtype="int16",
                           crs="EPSG:32636", transform=grid.transform) as d:
            d.write(img)
    return t, y


def read(path):
    return {k: np.asarray(v) for k, v in pq.read_table(path).to_pydict().items()}


def test_sample_tile_eligibility_and_bare_soil(tile):
    t, y = tile
    d = read(sample_tile(t, y, BCFG, CFG))
    assert {"tile", "month", "row", "col", "worldcover_code", "esri_code", "hand_label_id", "label",
            "building_fraction", "ndvi"} <= set(d)
    assert set(d["label"]) == {0, 1} and set(d["month"]) == set(range(1, 13))
    assert (d["col"] >= 5).all() and (d["row"] < 35).all()             # consensus built-up only
    assert (d["worldcover_code"] == 50).all() and (d["esri_code"] == 7).all()
    b, o = d["label"] == 1, d["label"] == 0
    assert (d["row"][b] >= 5).all() and (d["col"][b] < 30).all()       # bare-soil rows 0-4 dropped
    assert d["building_fraction"][b] == pytest.approx(0.8) and (d["building_fraction"][o] == 0).all()
    # building: rows 5-19 x cols 5-29 = 375 px; other: rows 20-34 x cols 5-29 = 375 px; all taken each month
    assert b.sum() == 12 * 375 and o.sum() == 12 * 375


def test_sample_tile_idempotent_and_bare_filter_off(tile):
    t, y = tile
    out = sample_tile(t, y, BCFG, CFG)
    m = out.stat().st_mtime_ns
    assert sample_tile(t, y, BCFG, CFG) == out and out.stat().st_mtime_ns == m
    off = BuiltupConfig.model_validate({**BCFG.model_dump(), "bare_soil": {"enabled": False}})
    out2 = sample_tile(t, y, off, CFG)
    assert out2 != out
    d = read(out2)
    assert (d["row"][d["label"] == 1] < 5).any()                       # not filtered now
    table = build_sample_table([t], y, BCFG, CFG)
    assert pq.read_table(table).num_rows == pq.read_table(out).num_rows


def test_sample_tile_errors(tile):
    t, y = tile
    stale = BuiltupConfig.model_validate({**BCFG.model_dump(), "roads": {"buffer_m": {"primary": 99}}})
    with pytest.raises(ValueError, match="different settings"):
        sample_tile(t, y, stale, CFG)
    builtup_label_path(t, y).unlink()
    with pytest.raises(FileNotFoundError, match="builtup-labels"):
        sample_tile(t, y, BCFG, CFG)
