import hashlib
from pathlib import Path

import pytest
import rasterio
import responses
import yaml
from pydantic import ValidationError

from landcover_v3 import labels, osm
from landcover_v3.config import Config, OtherRule, load_config
from landcover_v3.paths import label_meta_path, label_path
from tests.conftest import local
from tests.osm_fixture import HOUSE, line, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"
OTHER, AGRI, OHM, BUILDING, PARTIAL, NONE = (labels.OTHER, labels.AGRICULTURAL, labels.OTHER_HUMAN_MADE,
                                             labels.BUILDING, labels.PARTIAL, labels.UNLABELLED)
POSITIVE = [{"natural": "scrub"}, {"natural": "heath"}, {"natural": "grassland"}, {"natural": "bare_rock"},
            {"natural": "sand"}, {"natural": "scree"}, {"natural": "wood"}, {"landuse": "meadow"},
            {"landuse": "grass"}, {"landuse": "forest"}, {"leisure": "nature_reserve"},
            {"boundary": "protected_area"}]


def make_cfg(tmp_path, **rule) -> Config:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"]}
    raw["labels"]["other"].update(rule)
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
    rule = Config.model_fields["labels"].default.other
    assert rule.clearance_m == 20 and rule.min_coverage == 0.5
    for bad in ({"min_coverage": 0}, {"supersample": 0}, {"clearance_m": -1}, {"tags": {"natural": []}}):
        with pytest.raises(ValidationError):
            OtherRule(**bad)


def test_yaml_config_matches_the_defaults(tmp_path):
    assert make_cfg(tmp_path).labels.other == OtherRule()


def test_fingerprint_covers_the_rule_and_the_cache_key_only_the_parse_part(tmp_path):
    cfg = make_cfg(tmp_path)
    e = [osm.Extract("asia/jordan", "2026-12-01", "a" * 64)]
    base = labels.label_fingerprint(cfg, e)
    rule = cfg.labels.other
    for v in ({"clearance_m": 30}, {"min_coverage": 0.6}, {"tags": {"natural": ["scrub"]}}):
        other = cfg.model_copy(update={"labels": cfg.labels.model_copy(update={"other": rule.model_copy(update=v)})})
        assert labels.label_fingerprint(other, e) != base, v
    wider = cfg.model_copy(update={"labels": cfg.labels.model_copy(
        update={"other": rule.model_copy(update={"clearance_m": 30})})})
    assert osm.other_natural_key(cfg, e) == osm.other_natural_key(wider, e)


@responses.activate
def test_each_positive_tag_is_other_and_untagged_or_unlisted_pixels_are_unlabelled(tmp_path):
    cfg = make_cfg(tmp_path)
    pos = [(t, square(2 + 3 * (i % 12), 2, 4 + 3 * (i % 12), 4)) for i, t in enumerate(POSITIVE)]
    neg = [({"natural": "water"}, square(2, 10, 6, 14)), ({"landuse": "residential"}, square(10, 10, 14, 14))]
    pin(tmp_path, cfg, pos + neg)
    lab = read(cfg)
    for i, t in enumerate(POSITIVE):
        assert (lab[2:4, 2 + 3 * i:4 + 3 * i] == OTHER).all(), t
    assert (lab == OTHER).sum() == 4 * len(POSITIVE)
    assert (lab[5:] == NONE).all()                       # untagged and unlisted: not 'other'
    assert label_meta_path("36RUV").read_json()["other_class_px"] == 4 * len(POSITIVE)


@responses.activate
def test_wetland_beach_and_salt_flat_never_become_other(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "wetland"}, square(2, 2, 6, 6)), ({"natural": "beach"}, square(10, 2, 14, 6)),
                        ({"landuse": "salt_pond"}, square(18, 2, 22, 6)),
                        ({"natural": "scrub", "wetland": "salt_marsh"}, square(26, 2, 30, 6)),
                        ({"natural": "sand", "salt": "yes"}, square(2, 10, 6, 14)),
                        # a reserve covering a beach and a wetland: the beach and wetland are cut out of it
                        ({"leisure": "nature_reserve"}, square(0, 20, 40, 40)),
                        ({"natural": "beach"}, square(5, 25, 15, 35)), ({"natural": "wetland"}, square(25, 25, 35, 35))])
    lab = read(cfg)
    assert (lab[:20] == NONE).all()
    assert (lab[26:34, 6:14] == NONE).all() and (lab[26:34, 26:34] == NONE).all()
    assert (lab[21:25, 1:39] == OTHER).all() and (lab[21:39, 16:24] == OTHER).all()


@responses.activate
def test_other_within_20m_of_a_building_is_unlabelled_and_just_outside_is_kept(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "scrub"}, square(0, 0, 40, 40))], buildings=[HOUSE])
    lab = read(cfg)
    assert (lab[10:13, 10:13] == BUILDING).all()
    assert (lab[9:15, 9:15][(lab[9:15, 9:15] != BUILDING) & (lab[9:15, 9:15] != PARTIAL)] == NONE).all()
    assert (lab[8:16, 12] != OTHER).all() and (lab[12, 8:16] != OTHER).all()      # 2 px = 20 m on every side
    assert lab[7, 12] == OTHER and lab[12, 7] == OTHER and lab[16, 12] == OTHER and lab[12, 16] == OTHER
    assert lab[6, 6] == OTHER and lab[17, 17] == OTHER                           # corners are round, not square


@responses.activate
def test_clearance_is_configurable_and_zero_keeps_everything(tmp_path):
    pin(tmp_path, make_cfg(tmp_path), [({"natural": "scrub"}, square(0, 0, 40, 40))], buildings=[HOUSE])
    lab = read(make_cfg(tmp_path, clearance_m=0))
    assert lab[8, 8] == OTHER and lab[9, 9] == OTHER and lab[14, 14] in (OTHER, PARTIAL)


@responses.activate
def test_full_precedence_other_human_made_and_agricultural_beat_other_and_clear_around_them(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "scrub"}, square(0, 0, 40, 40)),
                        ({"landuse": "farmland"}, square(2, 2, 8, 8)),
                        ({"landuse": "industrial"}, square(30, 30, 36, 36)),
                        ({"highway": "motorway"}, line(0, 20.5, 40, 20.5))])
    lab = read(cfg)
    assert (lab[2:8, 2:8] == AGRI).all() and (lab[30:36, 30:36] == OHM).all()
    assert (lab[20, 5:35] == OHM).all()
    assert (lab[11:17, :] == OTHER).all() and (lab[24:28, :28] == OTHER).all()     # beyond 20 m of everything
    assert (lab[2:8, 10] == OTHER).all()
    assert (lab[17:24] != OTHER).all()                                              # 20 m round the motorway
    assert (lab[8:10, 2:8] == NONE).all() and (lab[2:8, 8:10] == NONE).all()        # 20 m round agriculture
    assert (lab[28:38, 28:38][lab[28:38, 28:38] != OHM] == NONE).all()


@responses.activate
def test_other_coverage_band_and_threshold(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "scrub"}, square(0, 30.3, 40, 38.2))])    # row 30: 0.7, row 38: 0.2
    lab, cov = read(cfg, band=6)
    assert (lab[30, 2:38] == OTHER).all() and (cov[30, 2:38] == 75).all()
    assert (lab[38, 2:38] == PARTIAL).all() and (cov[38, 2:38] == 25).all()


@responses.activate
def test_features_are_parsed_once_and_changing_the_rule_rebuilds_labels(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"natural": "scrub"}, square(2, 2, 6, 6))])
    calls = []
    real = osm.parse_other_natural
    monkeypatch.setattr(osm, "parse_other_natural", lambda *a, **k: calls.append(1) or real(*a, **k))
    osm.tile_other_natural(cfg, "36RUV")
    osm.tile_other_natural(cfg, "36RUV")
    assert len(calls) == 1
    first = labels.build_tile_labels(cfg, "36RUV")
    assert labels.build_tile_labels(cfg, "36RUV").skipped
    again = labels.build_tile_labels(make_cfg(tmp_path, clearance_m=5), "36RUV")
    assert not again.skipped and again.other_class_px == first.other_class_px == 16
    assert len(calls) == 1                                  # clearance is not a parse input
