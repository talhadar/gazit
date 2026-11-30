import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from landcover.runs import read_manifest

from landcover import train as T
from landcover.config import load_config
from landcover.features import feature_names

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")


def _table(path, tiles, n=60, seed=0):
    rng = np.random.default_rng(seed)
    names = feature_names(CFG.features.groups)
    rows = len(tiles) * n
    y = np.tile(np.arange(4), rows // 4 + 1)[:rows]
    cols = {"tile": pa.array(np.repeat(tiles, n)), "label": pa.array(y, pa.uint8())}
    for i, f in enumerate(names):
        v = rng.normal(size=rows) + (y * 2.0 if i < 5 else 0)
        cols[f] = pa.array(v.astype(np.float32))
    pq.write_table(pa.table(cols), path)


def test_class_metrics():
    m = T.class_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3)
    assert m["accuracy"] == 0.75
    assert m["recall"][:2] == [0.5, 1.0] and m["precision"][2] is None


def _cfg(backend="lightgbm", n_trials=0):
    m = CFG.model.model_copy(update={"backend": backend,
                                     "tuning": CFG.model.tuning.model_copy(update={"n_trials": n_trials})})
    return CFG.model_copy(update={"model": m})


def test_train_run(tmp_path):
    s = tmp_path / "s.parquet"
    _table(s, ["36RUV", "36SXA", "36RYV"])
    run = T.train_model(2021, _cfg(), s)
    assert {p.name for p in run.list().objects} == {"model.txt", "cv_metrics.json", "manifest.json",
                                                    "feature_importance.csv", ".claim"}
    man = read_manifest(run)
    assert man["manifest_version"] == 2 and "/" not in run.name
    assert man["features"] == feature_names(CFG.features.groups)
    assert man["train_tiles"] == ["36RUV", "36RYV", "36SXA"]
    assert set((run / "cv_metrics.json").read_json()["folds"]) == set(man["train_tiles"])
    assert T.train_model(2021, _cfg(), s).name != run.name  # runs never overwrite


@pytest.mark.parametrize("backend,fname", [("lightgbm", "model.txt"), ("xgboost", "model.json")])
def test_tuned_backends_compatible_manifest(tmp_path, backend, fname):
    s = tmp_path / "s.parquet"
    _table(s, ["36RUV", "36SXA", "36RYV"])
    run = T.train_model(2021, _cfg(backend, n_trials=3), s)
    man = read_manifest(run)
    assert (run / fname).exists() and man["model_file"] == fname and man["backend"] == backend
    assert man["tuned"] and man["n_trials"] == 3 and man["best_params"]
    assert man["features"] == feature_names(CFG.features.groups)
    assert len((run / "tuning_trials.json").read_json()) == 3
    assert (run / "feature_importance.csv").read_text().count("\n") == len(man["features"])


def test_holdout_refused(tmp_path):
    s = tmp_path / "s.parquet"
    _table(s, ["36RUV", "40RCN"])
    with pytest.raises(ValueError, match="held-out"):
        T.train_model(2021, _cfg(), s)


def test_compare_runs_reports_deltas():
    from landcover.train import compare_runs
    fold = lambda f: {"macro_f1": f, "f1": [f, f, f, f]}  # noqa: E731
    b = {"mean_accuracy": 0.8, "mean_macro_f1": 0.7, "folds": {"A": fold(0.7), "B": fold(0.7)}}
    a = {"mean_accuracy": 0.85, "mean_macro_f1": 0.75, "folds": {"A": fold(0.8), "B": fold(0.7)}}
    r = compare_runs(b, a)
    assert r["mean_macro_f1"]["delta"] == 0.05 and r["per_tile_macro_f1"]["A"]["delta"] == 0.1
    assert r["per_class_f1"]["after"][0] == 0.75


def test_baseline_run_id_recorded_and_comparison_written(tmp_path):
    s = tmp_path / "s.parquet"
    _table(s, ["36RUV", "36SXA", "36RYV"])
    first = T.train_model(2021, _cfg(), s)
    second = T.train_model(2021, _cfg(), s, baseline=first.name)
    cmp = (second / "comparison.json").read_json()
    assert cmp["baseline"] == first.name and "mean_macro_f1" in cmp


def test_unknown_baseline_fails_before_training_output(tmp_path):
    s = tmp_path / "s.parquet"
    _table(s, ["36RUV", "36SXA", "36RYV"])
    with pytest.raises(FileNotFoundError, match="nope"):
        T.train_model(2021, _cfg(), s, baseline="nope")
