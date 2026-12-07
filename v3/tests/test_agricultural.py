import hashlib
from pathlib import Path

import pytest
import rasterio
import responses
import yaml
from pydantic import ValidationError

from landcover_v3 import labels, osm
from landcover_v3.config import AgriculturalRule, Config, load_config
from landcover_v3.paths import label_meta_path, label_path
from tests.conftest import local
from tests.osm_fixture import HOUSE, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"
AGRI, OHM, BUILDING, PARTIAL, NONE = (labels.AGRICULTURAL, labels.OTHER_HUMAN_MADE, labels.BUILDING,
                                      labels.PARTIAL, labels.UNLABELLED)
LISTED = ["farmland", "orchard", "vineyard", "greenhouse_horticulture", "plant_nursery", "allotments"]


def make_cfg(tmp_path, **rule) -> Config:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"]}
    raw["labels"]["agricultural"].update(rule)
    path = tmp_path / "v3.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def pin(tmp_path, cfg, features, buildings=()):
    src = tmp_path / "fx" / "x.osm.pbf"
    write_pbf(src, list(buildings), features)
    body = src.read_bytes()
    responses.add(responses.GET, URL, body=body)
    responses.add(responses.GET, URL + ".md5", body=hashlib.md5(body).hexdigest())  # noqa: S324
    osm.fetch_extracts(cfg)
    write_composite()


def read(cfg, band=1, tile="36RUV"):
    labels.build_tile_labels(cfg, tile)
    with rasterio.open(local(label_path(tile))) as ds:
        return ds.read(band) if band == 1 else (ds.read(1), ds.read(band))


def test_config_defaults_and_validation():
    rule = Config.model_fields["labels"].default.agricultural
    assert rule.tags == {"landuse": LISTED} and rule.min_coverage == 0.5
    for bad in ({"min_coverage": 0}, {"supersample": 0}, {"tags": {"landuse": []}}):
        with pytest.raises(ValidationError):
            AgriculturalRule(**bad)


def test_yaml_config_matches_the_defaults(tmp_path):
    assert make_cfg(tmp_path).labels.agricultural == AgriculturalRule()


def test_fingerprint_and_cache_key_cover_tag_list_and_threshold(tmp_path):
    cfg = make_cfg(tmp_path)
    e = [osm.Extract("asia/jordan", "2026-12-01", "a" * 64)]
    base = labels.label_fingerprint(cfg, e)
    rule = cfg.labels.agricultural
    for v in ({"tags": {"landuse": ["farmland"]}}, {"min_coverage": 0.6}):
        other = cfg.model_copy(update={"labels": cfg.labels.model_copy(
            update={"agricultural": rule.model_copy(update=v)})})
        assert labels.label_fingerprint(other, e) != base, v
    narrower = cfg.model_copy(update={"labels": cfg.labels.model_copy(
        update={"agricultural": rule.model_copy(update={"tags": {"landuse": ["farmland"]}})})})
    assert osm.agricultural_key(cfg, e) != osm.agricultural_key(narrower, e)


@responses.activate
def test_each_listed_tag_is_agricultural_and_unlisted_values_are_not(tmp_path):
    cfg = make_cfg(tmp_path)
    listed = [({"landuse": v}, square(2 + 5 * i, 2, 6 + 5 * i, 6)) for i, v in enumerate(LISTED)]
    unlisted = [({"landuse": v}, square(2 + 5 * i, 10, 6 + 5 * i, 14))
                for i, v in enumerate(["meadow", "grass", "farmyard", "forest", "residential", "orchard_x"])]
    pin(tmp_path, cfg, listed + unlisted + [({"natural": "scrub"}, square(2, 20, 6, 24)),
                                            ({"crop": "wheat"}, square(10, 20, 14, 24))])
    lab = read(cfg)
    for i in range(len(LISTED)):
        assert (lab[2:6, 2 + 5 * i:6 + 5 * i] == AGRI).all(), LISTED[i]
    assert (lab[8:] == NONE).all() and (lab == AGRI).sum() == 16 * len(LISTED)
    assert label_meta_path("36RUV").read_json()["agricultural_px"] == 16 * len(LISTED)


@responses.activate
def test_threshold_partial_and_coverage_band(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"landuse": "farmland"}, square(0, 0.3, 40, 20.2))])   # row 0: 0.7, row 20: 0.2
    lab, cov = read(cfg, band=4)
    assert (lab[0, 2:38] == AGRI).all() and (cov[0, 2:38] == 75).all()
    assert (lab[20, 2:38] == PARTIAL).all() and (cov[20, 2:38] == 25).all()
    assert (lab[21] == NONE).all()


@responses.activate
def test_precedence_building_then_other_human_made_then_agricultural(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"landuse": "farmland"}, square(0, 0, 30, 30)),
                        ({"landuse": "industrial"}, square(20, 20, 30, 30))], buildings=[HOUSE])
    lab = read(cfg)
    assert (lab[10:13, 10:13] == BUILDING).all()
    assert (lab[20:30, 20:30] == OHM).all()
    assert lab[5, 5] == AGRI and lab[19, 5] == AGRI
    assert label_meta_path("36RUV").read_json()["agricultural_px"] == 900 - 9 - 100


@responses.activate
def test_features_are_parsed_once_and_changing_the_rule_rebuilds_labels(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"landuse": "farmland"}, square(2, 2, 6, 6)), ({"landuse": "orchard"}, square(10, 2, 14, 6))])
    calls = []
    real = osm.parse_agricultural
    monkeypatch.setattr(osm, "parse_agricultural", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert len(osm.tile_agricultural(cfg, "36RUV")) == 2
    osm.tile_agricultural(cfg, "36RUV")
    assert len(calls) == 1
    first = labels.build_tile_labels(cfg, "36RUV")
    assert labels.build_tile_labels(cfg, "36RUV").skipped
    farm_only = make_cfg(tmp_path, tags={"landuse": ["farmland"]})
    again = labels.build_tile_labels(farm_only, "36RUV")
    assert not again.skipped and again.agricultural_px == 16 == first.agricultural_px // 2
    assert len(calls) == 2
