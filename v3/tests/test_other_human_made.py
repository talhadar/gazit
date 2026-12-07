import hashlib
from pathlib import Path

import numpy as np
import pytest
import rasterio
import responses
import yaml
from pydantic import ValidationError

from landcover_v3 import labels, osm
from landcover_v3.config import Config, OtherHumanMadeRule, load_config
from landcover_v3.paths import label_meta_path, label_path
from tests.conftest import local
from tests.osm_fixture import HOUSE, line, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"
OHM, BUILDING, PARTIAL, NONE = labels.OTHER_HUMAN_MADE, labels.BUILDING, labels.PARTIAL, labels.UNLABELLED


def make_cfg(tmp_path, **rule) -> Config:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"]}
    raw["labels"]["other_human_made"].update(rule)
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


def read(cfg, tile="36RUV"):
    labels.build_tile_labels(cfg, tile)
    with rasterio.open(local(label_path(tile))) as ds:
        return ds.read(1), ds.read(3)


def test_config_defaults_and_validation():
    rule = Config.model_fields["labels"].default.other_human_made
    assert rule.line_widths_m["railway=rail"] == 6 and rule.min_coverage == 0.5
    assert "residential" in rule.exclude_tags["landuse"] and "pitch" in rule.exclude_tags["leisure"]
    for bad in ({"min_coverage": 0}, {"line_widths_m": {"highway": 5}}, {"line_widths_m": {"highway=x": 0}}):
        with pytest.raises(ValidationError):
            OtherHumanMadeRule(**bad)


def test_yaml_config_matches_the_defaults(tmp_path):
    assert make_cfg(tmp_path).labels.other_human_made == OtherHumanMadeRule()


def test_fingerprint_covers_width_table_tag_lists_and_threshold(tmp_path):
    cfg = make_cfg(tmp_path)
    e = [osm.Extract("asia/jordan", "2026-12-01", "a" * 64)]
    base = labels.label_fingerprint(cfg, e)
    rule = cfg.labels.other_human_made
    variants = [
        {"line_widths_m": {**rule.line_widths_m, "highway=primary": 15}},
        {"area_tags": {**rule.area_tags, "landuse": ["industrial"]}},
        {"exclude_tags": {**rule.exclude_tags, "landuse": ["residential"]}},
        {"min_coverage": 0.6},
    ]
    for v in variants:
        other = cfg.model_copy(update={"labels": cfg.labels.model_copy(
            update={"other_human_made": rule.model_copy(update=v)})})
        assert labels.label_fingerprint(other, e) != base, v
    assert osm.other_key(cfg, e) != osm.other_key(
        cfg.model_copy(update={"labels": cfg.labels.model_copy(update={"other_human_made": rule.model_copy(
            update={"line_widths_m": {"highway=primary": 14}})})}), e)


def test_line_width_uses_the_table_and_skips_excluded_and_tunnels():
    rule = OtherHumanMadeRule()
    assert osm.line_width({"highway": "primary"}, rule) == 14
    assert osm.line_width({"railway": "rail"}, rule) == 6
    assert osm.line_width({"highway": "footway"}, rule) is None
    assert osm.line_width({"highway": "primary", "tunnel": "yes"}, rule) is None
    assert osm.line_width({"highway": "primary", "tunnel": "no"}, rule) == 14
    assert osm.line_width({"highway": "service", "military": "airfield"}, rule) is None
    assert osm.line_width({"highway": "primary", "railway": "rail"}, rule) == 14


@responses.activate
def test_lines_are_buffered_by_the_width_table(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [
        ({"highway": "tertiary"}, line(0, 20.5, 40, 20.5)),        # 10 m: exactly pixel row 20
        ({"railway": "rail"}, line(0, 30.5, 40, 30.5)),            # 6 m: 0.6 of row 30
        ({"highway": "footway"}, line(0, 5.5, 40, 5.5)),           # not in the table
        ({"highway": "primary", "tunnel": "yes"}, line(0, 8.5, 40, 8.5)),
    ])
    lab, cov = read(cfg)
    assert (lab[20, 2:38] == OHM).all() and (cov[20, 2:38] == 100).all()
    assert (lab[19, 2:38] == NONE).all() and (lab[21, 2:38] == NONE).all()
    assert (lab[30, 2:38] == OHM).all() and (cov[30, 2:38] == 50).all()   # 0.2..0.8 -> 2 of 4 sample rows
    assert (lab[5] == NONE).all() and (lab[8] == NONE).all()


@responses.activate
def test_coverage_below_threshold_is_partial_and_fractions_are_recorded(tmp_path):
    cfg = make_cfg(tmp_path, line_widths_m={"highway=service": 8})
    pin(tmp_path, cfg, [({"highway": "service"}, line(0, 20.1, 40, 20.1))])   # 8 m wide: rows 19.7..20.5
    lab, cov = read(cfg)
    assert (cov[19, 2:38] == 25).all() and (lab[19, 2:38] == PARTIAL).all()
    assert (cov[20, 2:38] == 50).all() and (lab[20, 2:38] == OHM).all()


@responses.activate
def test_tagged_areas_are_labelled_and_excluded_landuses_never_are(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [
        ({"landuse": "industrial"}, square(2, 2, 6, 6)),
        ({"amenity": "parking"}, square(10, 2, 14, 6)),
        ({"power": "plant", "plant:source": "solar"}, square(18, 2, 22, 6)),
        ({"aeroway": "apron"}, square(26, 2, 30, 6)),
        ({"landuse": "residential"}, square(2, 10, 6, 14)),
        ({"landuse": "cemetery"}, square(10, 10, 14, 14)),
        ({"aeroway": "aerodrome"}, square(18, 10, 22, 14)),
        ({"leisure": "pitch"}, square(26, 10, 30, 14)),
        ({"landuse": "military"}, square(2, 16, 6, 20)),
        ({"landuse": "industrial", "military": "barracks"}, square(10, 16, 14, 20)),
        ({"landuse": "brownfield"}, square(18, 16, 22, 20)),
    ])
    lab, _ = read(cfg)
    for c0 in (2, 10, 18, 26):
        assert (lab[2:6, c0:c0 + 4] == OHM).all(), c0
    assert (lab[10:20, 2:30] != OHM).all()
    assert (lab[10:20, 2:30] == NONE).all()


@responses.activate
def test_parking_inside_a_residential_area_is_still_labelled(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"landuse": "residential"}, square(0, 0, 20, 20)),
                        ({"amenity": "parking"}, square(4, 4, 8, 8))])
    lab, _ = read(cfg)
    assert (lab[4:8, 4:8] == OHM).all() and (lab == OHM).sum() == 16


@responses.activate
def test_building_wins_over_other_human_made_on_overlap(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"landuse": "industrial"}, square(8, 8, 18, 18))], buildings=[HOUSE])
    lab, cov = read(cfg)
    assert (lab[10:13, 10:13] == BUILDING).all()
    assert cov[11, 11] == 100                       # the industrial polygon still covers it in band 3
    assert lab[9, 9] == OHM and lab[17, 17] == OHM
    meta = label_meta_path("36RUV").read_json()
    assert meta["building_px"] == 9 and meta["other_human_made_px"] == 100 - 9


@responses.activate
def test_features_are_parsed_once_and_cache_follows_the_rule(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, [({"highway": "primary"}, line(0, 20.5, 40, 20.5)),
                        ({"landuse": "residential"}, square(2, 2, 6, 6)),
                        ({"landuse": "quarry"}, square(10, 2, 14, 6))])
    calls = []
    real = osm.parse_other_human_made
    monkeypatch.setattr(osm, "parse_other_human_made", lambda *a, **k: calls.append(1) or real(*a, **k))
    areas, lines = osm.tile_other_human_made(cfg, "36RUV")
    assert len(areas) == 1 and [w for w, _ in lines] == [14]
    osm.tile_other_human_made(cfg, "36RUV")
    assert len(calls) == 1
    narrower = make_cfg(tmp_path, line_widths_m={"highway=primary": 3})
    assert [w for w, _ in osm.tile_other_human_made(narrower, "36RUV")[1]] == [3]
    assert len(calls) == 2


@responses.activate
def test_changing_the_threshold_rebuilds_labels(tmp_path):
    cfg = make_cfg(tmp_path, line_widths_m={"highway=service": 8})
    pin(tmp_path, cfg, [({"highway": "service"}, line(0, 20.1, 40, 20.1))])
    first = labels.build_tile_labels(cfg, "36RUV")
    assert labels.build_tile_labels(cfg, "36RUV").skipped
    strict = make_cfg(tmp_path, line_widths_m={"highway=service": 8}, min_coverage=0.6)
    again = labels.build_tile_labels(strict, "36RUV")
    assert not again.skipped and again.other_px == 0 < first.other_px
