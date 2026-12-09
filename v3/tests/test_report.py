import hashlib
from pathlib import Path

import numpy as np
import pytest
import rasterio
import responses
import yaml
from pydantic import ValidationError
from rasterio.transform import from_origin

from landcover_v3 import cli, labels, osm, report
from landcover_v3.config import Config, ReportRule, load_config
from landcover_v3.paths import composite_water_path, label_report_path, label_report_preview_path
from tests.conftest import local
from tests.osm_fixture import HOUSE, SIZE, X0, Y0, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"
FEATURES = [({"landuse": "farmland"}, square(20, 5, 30, 15)),     # 100 agricultural px, window (0, 20)
            ({"natural": "water"}, square(5, 5, 9, 9))]            # 16 water px, with the house in window (0, 0)


def make_cfg(tmp_path, role="train", min_class_pixels=20) -> Config:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"]}
    raw["labels"]["min_class_pixels"] = min_class_pixels
    raw["report"] = {"preview_windows": 2, "window_px": 20}
    raw["tiles"]["train"] = [t for t in raw["tiles"]["train"] if t != "36RUV"]
    raw["tiles"][role if role != "train" else "train"] += ["36RUV"]
    path = tmp_path / "v3.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def pin(tmp_path, cfg, build=True):
    src = tmp_path / "fx" / "x.osm.pbf"
    write_pbf(src, [HOUSE], FEATURES)
    body = src.read_bytes()
    responses.add(responses.GET, URL, body=body)
    responses.add(responses.GET, URL + ".md5", body=hashlib.md5(body).hexdigest())  # noqa: S324
    osm.fetch_extracts(cfg)
    write_composite()
    if build:
        labels.build_tile_labels(cfg, "36RUV")


def write_sidecar(share, valid, month):
    with composite_water_path("36RUV", 2026, month).write() as p, rasterio.open(
            p, "w", driver="GTiff", height=SIZE, width=SIZE, count=2, dtype="float32", crs="EPSG:32636",
            transform=from_origin(X0, Y0, 10, 10)) as d:
        d.write(np.stack([np.full((SIZE, SIZE), share, np.float32), np.full((SIZE, SIZE), valid, np.float32)]))


def tile(rep, name="36RUV"):
    return next(t for t in rep["tiles"] if t["tile"] == name)


def test_config_defaults_and_validation():
    assert Config.model_fields["labels"].default.min_class_pixels == 1000
    assert Config.model_fields["report"].default == ReportRule()
    with pytest.raises(ValidationError):
        ReportRule(window_px=0)
    with pytest.raises(ValidationError):
        Config.model_fields["labels"].annotation(min_class_pixels=-1)


def test_yaml_config_matches_the_defaults():
    raw = yaml.safe_load(CONFIG.read_text())
    assert raw["labels"]["min_class_pixels"] == Config.model_fields["labels"].default.min_class_pixels
    assert ReportRule(**raw["report"]) == ReportRule()


def test_class_diversity_prefers_mixed_labelled_windows():
    one = np.full((4, 4), labels.BUILDING, np.uint8)
    mixed = np.array([[labels.BUILDING] * 2 + [labels.AGRICULTURAL] * 2] * 4, np.uint8)
    blank = np.full((4, 4), labels.UNLABELLED, np.uint8)
    none = np.zeros((4, 4), bool)
    assert report.class_diversity(mixed, none) > report.class_diversity(one, none) == 0
    assert report.class_diversity(blank, none) == 0
    assert report.class_diversity(one, np.eye(4, dtype=bool)) > 0          # OSM water counts as a class


@pytest.mark.parametrize("min_px,expected", [
    (0, []), (10, ["building", "other_human_made", "other"]),
    (50, ["water", "building", "other_human_made", "other"])])
def test_min_class_pixels_selects_insufficient_classes(min_px, expected):
    counts = {"water": 16, "agricultural": 100, "building": 9, "other_human_made": 0, "other": 0}
    assert sorted(report.insufficient_classes(counts, min_px)) == sorted(expected)
    assert sorted(report.sampleable_classes(counts, min_px) + expected) == sorted(report.CLASS_NAMES.values())


@responses.activate
def test_report_counts_unlabelled_share_identity_and_thresholds(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg)
    rep = report.write_report(cfg, ["36RUV"])
    t = tile(rep)
    assert t["counts"] == {"water": 16, "agricultural": 100, "building": 9, "other_human_made": 0, "other": 0}
    assert t["pixels"] == SIZE * SIZE
    assert t["unlabelled_px"] + t["partial_px"] + 100 + 9 == SIZE * SIZE      # band 1: static classes only (no water)
    assert 0 < t["unlabelled_share"] < 1
    assert rep["fingerprint"] == labels.label_fingerprint(cfg)
    assert rep["osm"][0]["region"] == "asia/jordan" and len(rep["osm"][0]["sha256"]) == 64
    assert rep["thresholds"]["min_class_pixels"] == 20 and rep["thresholds"]["other_clearance_m"] == 20
    # machine-readable and human-readable output, both in storage
    assert label_report_path(".json").read_json()["tiles"][0]["counts"] == t["counts"]
    md = label_report_path(".md").read_text()
    assert "36RUV" in md and rep["fingerprint"] in md and "asia/jordan" in md and "min_class_pixels=20" in md


@responses.activate
def test_training_tile_gives_no_samples_of_a_class_below_min_class_pixels(tmp_path):
    cfg = make_cfg(tmp_path, "train", 20)
    pin(tmp_path, cfg)
    t = tile(report.write_report(cfg, ["36RUV"]))
    assert t["role"] == "train"
    assert set(t["insufficient"]) == {"water", "building", "other_human_made", "other"}
    assert t["training_samples_from"] == ["agricultural"] and "building" not in t["training_samples_from"]
    assert "no samples: " in label_report_path(".md").read_text()
    low = make_cfg(tmp_path, "train", 5)         # a lower threshold lets the 9 building px and 16 water px through
    t = tile(report.build_report(low, ["36RUV"]))
    assert t["training_samples_from"] == ["water", "agricultural", "building"]


@responses.activate
def test_holdout_tile_reports_the_class_as_insufficient(tmp_path):
    cfg = make_cfg(tmp_path, "holdout", 20)
    pin(tmp_path, cfg)
    t = tile(report.write_report(cfg, ["36RUV"]))
    assert t["role"] == "holdout" and "building" in t["insufficient"] and "agricultural" not in t["insufficient"]
    assert t["training_samples_from"] is None
    assert "INSUFFICIENT: " in label_report_path(".md").read_text()


@responses.activate
def test_water_counts_use_the_peak_month_and_months_are_listed(tmp_path):
    cfg = make_cfg(tmp_path, min_class_pixels=10)
    pin(tmp_path, cfg)
    assert tile(report.build_report(cfg, ["36RUV"]))["counts"]["water"] == 16      # no sidecars: OSM water px
    write_sidecar(0.9, 6, 1)        # wet: the 16 OSM water px stay water
    write_sidecar(0.0, 6, 7)        # dry: OSM water but no SCL water -> unlabelled
    t = tile(report.build_report(cfg, ["36RUV"]))
    assert set(t["water_months"]) == {"2026-01", "2026-07"}
    assert t["water_months"]["2026-01"]["counts"]["water"] == 16 and t["water_months"]["2026-07"]["counts"]["water"] == 0
    assert t["counts"]["water"] == 16


@responses.activate
def test_previews_cover_the_most_class_diverse_windows(tmp_path):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg)
    write_sidecar(0.9, 6, 1)
    scan = report._scan(cfg, "36RUV")
    ranked = sorted(scan.windows, key=lambda w: -w[0])
    assert (ranked[0][1], ranked[0][2]) == (0, 0)             # house + water: two classes in one window
    assert ranked[0][0] > ranked[1][0] >= 0                   # a single-class window scores 0
    t = tile(report.write_report(cfg, ["36RUV"]))
    assert len(t["previews"]) == 2                            # preview_windows
    for n in (1, 2):
        assert label_report_preview_path("36RUV", n).exists()
        with rasterio.open(local(label_report_preview_path("36RUV", n))) as png:
            assert (png.count, png.height, png.width) == (3, 20, 80)     # imagery | labels | fractions | SCL share


@responses.activate
def test_missing_and_stale_label_rasters_are_reported_not_hidden(tmp_path, capsys):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg, build=False)
    assert tile(report.build_report(cfg, ["36RUV"]))["status"] == "missing"
    labels.build_tile_labels(cfg, "36RUV")
    raw = yaml.safe_load((tmp_path / "v3.yaml").read_text())
    raw["labels"]["building"]["min_coverage"] = 0.6
    (tmp_path / "v3.yaml").write_text(yaml.safe_dump(raw))
    assert tile(report.build_report(load_config(tmp_path / "v3.yaml"), ["36RUV"]))["status"] == "stale"


@responses.activate
def test_cli_labels_report(tmp_path, capsys):
    cfg = make_cfg(tmp_path)
    pin(tmp_path, cfg)
    assert cli.main(["labels", "report", "-c", str(tmp_path / "v3.yaml"), "--tile", "36RUV"]) == 0
    out = capsys.readouterr().out
    assert "Label coverage report" in out and "36RUV" in out
    assert label_report_path(".json").exists()
    assert cli.main(["labels", "report", "-c", str(tmp_path / "v3.yaml"), "--tile", "36SXA"]) == 1   # no labels built
