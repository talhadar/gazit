import hashlib
from pathlib import Path

import numpy as np
import pytest
import rasterio
import responses
import yaml
from pydantic import ValidationError
from rasterio.transform import from_origin

from landcover_v3 import labels, osm, water
from landcover_v3.config import Config, WaterRule, load_config
from landcover_v3.paths import composite_water_path, label_meta_path, label_path
from tests.conftest import local
from tests.osm_fixture import SIZE, X0, Y0, lonlat, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"
W, U, AGRI, BUILDING = labels.WATER, labels.UNLABELLED, labels.AGRICULTURAL, labels.BUILDING
NAN = np.nan


def make_cfg(tmp_path, **rule) -> Config:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"]}
    raw["labels"]["water"].update(rule)
    path = tmp_path / "v3.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def pin(tmp_path, cfg, features, box=None):
    src = tmp_path / "fx" / "x.osm.pbf"
    write_pbf(src, [], list(features), box=box)
    body = src.read_bytes()
    responses.add(responses.GET, URL, body=body)
    responses.add(responses.GET, URL + ".md5", body=hashlib.md5(body).hexdigest())  # noqa: S324
    osm.fetch_extracts(cfg)
    write_composite()


def read_static(cfg, tile="36RUV"):
    labels.build_tile_labels(cfg, tile)
    with rasterio.open(local(label_path(tile))) as ds:
        return ds.read(1), ds.read(5)


def coast(col):
    """A coastline running south through column ``col`` of the test grid; the sea (on its right) is to the west."""
    return ({"natural": "coastline"}, [lonlat(col, -8000), lonlat(col, 8000)])


# ---- the water table: one test per row ---------------------------------------------------------------------------

RULE = WaterRule()
# columns: static class, OSM water coverage %, SCL share, valid obs -> expected class
TABLE = [
    ("osm water, share >= 0.5 -> water",        AGRI, 100, 0.5, 5, W),
    ("osm water, share 1.0 -> water",           BUILDING, 100, 1.0, 3, W),
    ("osm water, share <= 0.1 -> unlabelled",   AGRI, 100, 0.1, 5, U),
    ("osm water, share 0 -> unlabelled",        AGRI, 100, 0.0, 5, U),
    ("osm water, in between -> unlabelled",     AGRI, 100, 0.3, 5, U),
    ("osm water, just under 0.5 -> unlabelled", AGRI, 100, 0.49, 5, U),
    ("no osm water, share >= 0.7 -> unlabelled", AGRI, 0, 0.7, 5, U),
    ("no osm water, share 1.0 -> unlabelled",   AGRI, 0, 1.0, 5, U),
    ("no osm water, share just under 0.7 -> static", AGRI, 0, 0.69, 5, AGRI),
    ("no osm water, no scl water -> static",    BUILDING, 0, 0.0, 5, BUILDING),
    ("partial osm water (< 0.5) counts as none -> static", AGRI, 40, 0.2, 5, AGRI),
    ("osm water at exactly min coverage",       AGRI, 50, 0.9, 5, W),
    ("osm water, fewer than 3 obs -> unlabelled", AGRI, 100, 1.0, 2, U),
    ("land, fewer than 3 obs -> unlabelled",    AGRI, 0, 0.0, 2, U),
    ("land, no valid obs (NaN share) -> unlabelled", AGRI, 0, NAN, 0, U),
    ("osm water, no valid obs (NaN share) -> unlabelled", AGRI, 100, NAN, 0, U),
    ("partial static class passes through on land", labels.PARTIAL, 0, 0.0, 5, labels.PARTIAL),
]


@pytest.mark.parametrize("name,static,osm_pct,share,n,expected", TABLE, ids=[t[0] for t in TABLE])
def test_water_table_row(name, static, osm_pct, share, n, expected):
    out = water.apply_water_overlay(np.array([[static]], np.uint8), np.array([[osm_pct]], np.uint8),
                                    np.array([[share]], np.float32), np.array([[n]], np.float32), RULE)
    assert out[0, 0] == expected


def test_thresholds_are_config():
    rule = WaterRule(water_min_share=0.8, dry_max_share=0.2, scl_only_min_share=0.9, min_valid_obs=5)
    f = lambda osm_pct, share, n: water.apply_water_overlay(  # noqa: E731
        np.array([[AGRI]], np.uint8), np.array([[osm_pct]], np.uint8), np.array([[share]], np.float32),
        np.array([[n]], np.float32), rule)[0, 0]
    assert f(100, 0.7, 9) == U and f(100, 0.8, 9) == W and f(0, 0.8, 9) == AGRI and f(0, 0.9, 9) == U
    assert f(100, 1.0, 4) == U


def test_config_defaults_and_validation():
    for bad in ({"min_coverage": 0}, {"supersample": 0}, {"min_valid_obs": 0}, {"tags": {"natural": []}},
                {"dry_max_share": 0.6}, {"scl_only_min_share": 0}):
        with pytest.raises(ValidationError):
            WaterRule(**bad)


def test_yaml_matches_defaults_and_everything_is_in_the_fingerprint(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.labels.water == WaterRule()
    e = [osm.Extract("asia/jordan", "2026-12-01", "a" * 64)]
    base = labels.label_fingerprint(cfg, e)
    for v in ({"min_valid_obs": 4}, {"water_min_share": 0.6}, {"dry_max_share": 0.2}, {"scl_only_min_share": 0.8},
              {"min_coverage": 0.6}, {"tags": {"natural": ["water"]}}, {"exclude_tags": {"water": ["basin"]}}):
        other = cfg.model_copy(update={"labels": cfg.labels.model_copy(
            update={"water": cfg.labels.water.model_copy(update=v)})})
        assert labels.label_fingerprint(other, e) != base, v
    narrower = cfg.model_copy(update={"labels": cfg.labels.model_copy(
        update={"water": cfg.labels.water.model_copy(update={"exclude_tags": {"water": ["basin"]}})})})
    assert osm.water_key(cfg, e) != osm.water_key(narrower, e)


# ---- OSM water areas and the sea ---------------------------------------------------------------------------------

@responses.activate
def test_water_tags_and_exclusions(tmp_path):
    cfg = make_cfg(tmp_path)
    cases = [  # (tags, is water)
        ({"natural": "water"}, True), ({"natural": "water", "water": "lake"}, True),
        ({"natural": "bay"}, True), ({"waterway": "riverbank"}, True), ({"landuse": "reservoir"}, True),
        ({"natural": "water", "water": "intermittent"}, False), ({"natural": "water", "water": "seasonal"}, False),
        ({"natural": "water", "water": "wastewater"}, False), ({"natural": "water", "water": "salt_pool"}, False),
        ({"natural": "water", "water": "basin"}, False), ({"natural": "water", "intermittent": "yes"}, False),
        ({"landuse": "reservoir", "seasonal": "summer"}, False), ({"natural": "wetland"}, False),
        ({"waterway": "river"}, False), ({"natural": "scrub"}, False),
    ]
    pin(tmp_path, cfg, [(t, square(1 + 2.5 * i, 2, 3 + 2.5 * i, 6)) for i, (t, _) in enumerate(cases)])
    static, wcov = read_static(cfg)
    for i, (tags, is_water) in enumerate(cases):
        c0 = int(1 + 2.5 * i) + 1
        assert (wcov[2:6, c0] == (100 if is_water else 0)).all(), tags
    assert label_meta_path("36RUV").read_json()["osm_water_px"] == int((wcov >= 50).sum())


@responses.activate
def test_sea_is_the_right_hand_side_of_the_coastline(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [coast(20)])
    _, wcov = read_static(cfg)
    assert (wcov[:, :19] == 100).all() and (wcov[:, 21:] == 0).all()
    assert label_meta_path("36RUV").read_json()["n_sea_polygons"] == 1


@responses.activate
def test_reversed_coastline_puts_the_sea_east(tmp_path):
    cfg = make_cfg(tmp_path)
    tags, pts = coast(20)
    pin(tmp_path, cfg, [(tags, pts[::-1])])
    _, wcov = read_static(cfg)
    assert (wcov[:, :19] == 0).all() and (wcov[:, 21:] == 100).all()


@responses.activate
def test_no_coastline_means_no_sea(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "water"}, square(5, 5, 9, 9))])
    _, wcov = read_static(cfg)
    assert wcov.max() == 100 and (wcov == 100).sum() == 16


@responses.activate
def test_tile_outside_extract_coverage_fails_instead_of_guessing(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [coast(20)], box=(31.0, 31.0, 31.1, 31.1))   # does not cover the tile's footprint
    with pytest.raises(osm.TileOutsideCoverage, match="36RUV"):
        labels.build_tile_labels(cfg, "36RUV")
    assert not label_path("36RUV").exists()


@responses.activate
def test_extract_without_header_box_fails(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [coast(20)], box=False)
    with pytest.raises(RuntimeError, match="bounding box"):
        labels.build_tile_labels(cfg, "36RUV")


@responses.activate
def test_water_features_parsed_once_and_cached(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "water"}, square(5, 5, 9, 9))])
    calls = []
    real = osm.parse_water
    monkeypatch.setattr(osm, "parse_water", lambda *a, **k: calls.append(1) or real(*a, **k))
    osm.tile_water(cfg, "36RUV")
    osm.tile_water(cfg, "36RUV")
    assert len(calls) == 1
    # a threshold change rebuilds the labels but reuses the cached features
    changed = make_cfg(tmp_path, water_min_share=0.6)
    assert not labels.build_tile_labels(changed, "36RUV").skipped and len(calls) == 1


# ---- the overlay at label-read time ------------------------------------------------------------------------------

def write_sidecar(share, valid, year=2026, month=1):
    with composite_water_path("36RUV", year, month).write() as p, rasterio.open(
            p, "w", driver="GTiff", height=SIZE, width=SIZE, count=2, dtype="float32", crs="EPSG:32636",
            transform=from_origin(X0, Y0, 10, 10)) as d:
        d.write(np.stack([np.full((SIZE, SIZE), share, np.float32), np.full((SIZE, SIZE), valid, np.float32)]))


@responses.activate
def test_monthly_labels_apply_the_overlay_per_month_and_store_nothing_per_month(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "water"}, square(5, 5, 9, 9)), ({"landuse": "farmland"}, square(20, 5, 24, 9))])
    static, _ = read_static(cfg)
    assert static[6, 20] == AGRI and static[6, 6] == U
    write_sidecar(0.9, 6, 2026, 1)      # wet month: SCL sees water everywhere
    write_sidecar(0.0, 6, 2026, 7)      # dry month: SCL sees none
    jan, jul = (water.monthly_labels(cfg, "36RUV", 2026, m) for m in (1, 7))
    assert (jan[5:9, 5:9] == W).all() and jan[6, 20] == U and jan[30, 30] == U   # SCL-only water -> unlabelled
    assert (jul[5:9, 5:9] == U).all() and jul[6, 20] == AGRI                      # OSM water but dry -> unlabelled
    with rasterio.open(local(label_path("36RUV"))) as ds:                         # the static raster is untouched
        assert (ds.read(1) == static).all()
    with pytest.raises(FileNotFoundError):
        water.monthly_labels(cfg, "36RUV", 2026, 2)                               # no sidecar for that month
