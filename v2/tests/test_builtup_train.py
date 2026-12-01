import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.conftest import make_run

from landcover.config import load_config
from landcover.runs import read_manifest
from landcover_v2.builtup_config import BuiltupConfig
from landcover_v2.builtup_sample import sample_key
from landcover_v2.builtup_train import KIND, check_parent, load_stage2_dataset, train_stage2
from landcover_v2.cli import build_parser
from landcover_v2.features import feature_names
from landcover_v2.paths import builtup_sample_table_path

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "single.yaml")
GROUPS = ["single_bands", "single_month"]
BCFG = BuiltupConfig.model_validate({
    "overture": {"release": "R1"}, "roads": {"buffer_m": {"primary": 20}},
    "infrastructure": {"land_use_classes": ["industrial"]}, "features": {"groups": GROUPS}})
TRAIN, HOLD = ["36RUV", "36SXA", "36RYV"], CFG.tiles.holdout[0]


@pytest.fixture
def env(tmp_path):
    parent = make_run("parent", {"kind": "single_image", "config_hash": "abc123"})
    names = feature_names(GROUPS)
    rng = np.random.default_rng(0)
    cols = {"tile": [], "label": []}
    X = []
    for t in [*TRAIN, HOLD]:
        y = rng.integers(0, 2, 300)
        x = rng.normal(size=(300, len(names)))
        x[:, 0] += 3 * y                                   # B02 separates the classes
        cols["tile"] += [t] * 300
        cols["label"] += y.tolist()
        X.append(x)
    X = np.concatenate(X)
    table = {"tile": pa.array(cols["tile"]), "label": pa.array(cols["label"], pa.uint8())}
    table.update({n: pa.array(X[:, i], pa.float32()) for i, n in enumerate(names)})
    path = builtup_sample_table_path(2021, sample_key(BCFG, CFG))
    with path.write() as p:
        pq.write_table(pa.table(table), p)
    return parent, path


def test_dataset_splits_holdout_tiles(env):
    _, path = env
    with path.read() as lp:
        ds, hold = load_stage2_dataset(lp, BCFG, CFG)
    assert sorted(set(ds.tiles)) == sorted(TRAIN) and set(hold.tiles) == {HOLD}
    assert set(ds.y) == {0, 1} and ds.X.shape[1] == len(feature_names(GROUPS))


def test_train_stage2_run_layout_metrics_and_manifest(env):
    parent, _ = env
    run = train_stage2(2021, CFG, BCFG, parent)
    assert run.name.startswith("v2b_") and (run / "model.txt").exists()
    cv = (run / "cv_metrics.json").read_json()
    assert cv["task"] == "binary" and set(cv["folds"]) == set(TRAIN)           # hold-out not among the CV folds
    f = cv["folds"][TRAIN[0]]
    assert len(f["precision"]) == len(f["recall"]) == 2 and 0.9 < f["macro_f1"] <= 1
    assert set(cv["per_class_mean"]) == {"building", "other_human_made"}
    assert set(cv["holdout"]) == {HOLD} and cv["holdout"][HOLD]["macro_f1"] > 0.9
    m = read_manifest(run)
    assert m["kind"] == KIND != "single_image"
    assert m["parent_run"] == "parent" and not any("/" in str(m[k]) for k in ("parent_run", "sample_table"))
    assert m["parent_config_hash"] == "abc123"
    assert m["overture_release"] == "R1" and m["features"] == feature_names(GROUPS)
    assert m["thresholds"]["labels"]["building_min_fraction"] == 0.5
    assert m["thresholds"]["bare_soil"]["ndvi_max"] == BCFG.bare_soil.ndvi_max
    assert m["train_tiles"] == sorted(TRAIN) and m["holdout_tiles"] == [HOLD]


def test_baseline_comparison_and_parent_check(env, tmp_path):
    parent, _ = env
    first = train_stage2(2021, CFG, BCFG, parent)
    second = train_stage2(2021, CFG, BCFG, parent, baseline=first)
    comp = (second / "comparison.json").read_json()
    assert comp["baseline"] == first.name and set(comp["per_tile_macro_f1"]) == set(TRAIN)
    with pytest.raises(FileNotFoundError, match="nope"):
        check_parent("nope")
    with pytest.raises(ValueError, match="stage-1"):
        check_parent(first)                                                    # a stage-2 run is not a valid parent


def test_test_set_hook(env, tmp_path):
    parent, _ = env
    cfg = BuiltupConfig.model_validate({**BCFG.model_dump(), "evaluation": {"test_set": str(tmp_path / "ts.geojson")}})
    assert cfg.sample_fingerprint() == BCFG.sample_fingerprint() and cfg.label_fingerprint() == BCFG.label_fingerprint()
    with pytest.raises(FileNotFoundError, match="test_set"):
        train_stage2(2021, CFG, cfg, parent)
    (tmp_path / "ts.geojson").write_text("{}")
    run = train_stage2(2021, CFG, cfg, parent)
    assert read_manifest(run)["test_set"] == "ts.geojson"  # a name, not a filesystem path


def test_cli_registers_builtup_train():
    a = build_parser().parse_args(["builtup-train", "-c", "x.yaml", "--parent-run", "r"])
    assert a.parent_run == "r" and a.baseline is None


def test_a_seasonal_run_is_a_valid_parent_and_is_recorded(env):
    _, _ = env
    seasonal = make_run("seasonal_parent", {"kind": "seasonal", "config_hash": "def456", "lag_offsets": [3, 6, 9]})
    assert check_parent(seasonal)[1]["kind"] == "seasonal"
    m = read_manifest(train_stage2(2021, CFG, BCFG, seasonal))
    assert m["parent_run"] == "seasonal_parent" and m["parent_kind"] == "seasonal"
    assert m["parent_config_hash"] == "def456"
    other = make_run("odd", {"kind": "something_else"})
    with pytest.raises(ValueError, match="single-image or seasonal"):
        check_parent(other)


def test_stage2_cv_for_a_new_parent_is_compared_with_the_existing_stage2_run(env):
    parent, _ = env
    seasonal = make_run("seasonal_parent", {"kind": "seasonal", "config_hash": "def456"})
    old = train_stage2(2021, CFG, BCFG, parent)
    new = train_stage2(2021, CFG, BCFG, seasonal, baseline=old)
    comp = (new / "comparison.json").read_json()
    assert comp["baseline"] == old.name and set(comp["per_tile_macro_f1"]) == set(TRAIN)
    assert "mean_macro_f1" in comp and len(comp["per_class_f1"]["after"]) == 2
