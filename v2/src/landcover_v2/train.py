"""Train the single-image classifier: leave-one-tile-out CV, final fit, versioned run directory.

Reuses v1's backends, CV loop, tuning and metrics; only the data loading, feature names and the
manifest differ.
"""
from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from landcover.backends import get_backend
from landcover.config import Config
from landcover.sample import sample_key
from landcover.train import Dataset, compare_runs, cross_validate, tune

from .features import feature_names
from landcover.storage import Ref, as_ref

from .paths import new_run_dir, sample_table_path

log = logging.getLogger("landcover_v2.train")


def load_dataset(path: Path, cfg: Config) -> Dataset:
    table = pq.read_table(path)
    feats = feature_names(cfg.features.groups)
    missing = [f for f in feats if f not in table.column_names]
    if missing:
        raise ValueError(f"sample table lacks {len(missing)} configured features, e.g. {missing[:3]}")
    tiles = np.array(table["tile"].to_pylist())
    bad = set(tiles) & set(cfg.tiles.holdout)
    if bad:
        raise ValueError(f"held-out tiles present in training samples: {sorted(bad)}")
    X = np.column_stack([table[f].to_numpy(zero_copy_only=False) for f in feats]).astype(np.float32)
    return Dataset(X, table["label"].to_numpy().astype(int), tiles, feats)


def train_model(year: int, cfg: Config, samples: "Ref | Path | str | None" = None,
                baseline: Path | None = None) -> Path:
    ref = as_ref(samples) if samples else sample_table_path(year, sample_key(cfg))
    if not ref.exists():
        raise FileNotFoundError(f"{ref} missing; run `sample` first")
    with ref.read() as local:
        return _train_model(year, cfg, local, baseline)


def _train_model(year: int, cfg: Config, samples: Path, baseline: Path | None) -> Path:
    backend = get_backend(cfg.model.backend)
    ds = load_dataset(samples, cfg)
    n_classes = max(cfg.classes.names) + 1
    if set(np.unique(ds.y)) != set(cfg.classes.names):
        raise ValueError(f"classes in samples {sorted(set(np.unique(ds.y)))} != configured {sorted(cfg.classes.names)}")
    train_tiles = sorted(set(ds.tiles))
    if len(train_tiles) < 2:
        raise ValueError("leave-one-tile-out CV needs at least 2 tiles")
    hand_n = int(pq.read_table(samples, columns=["hand_label_id"])["hand_label_id"].to_numpy().astype(bool).sum())
    log.info("training %s on %d samples, %d features, %d tiles", backend.name, len(ds.y),
             len(ds.features), len(train_tiles))

    user_params, trials = dict(cfg.model.params), None
    if cfg.model.tuning.n_trials > 0:
        user_params, trials = tune(ds, backend, cfg, n_classes)
    params = backend.full_params(user_params, n_classes, cfg.sampling.seed)
    cv = cross_validate(ds, backend, params, n_classes)
    cv.pop("oof_proba")
    rounds = max(cv["best_iteration_median"], 1)
    model = backend.fit(params, ds.X, ds.y, rounds=rounds)

    run = new_run_dir(cfg)
    model_file = model.save(run)
    (run / "cv_metrics.json").write_text(json.dumps(cv, indent=2))
    if baseline is not None:
        before = json.loads((Path(baseline) / "cv_metrics.json").read_text())
        (run / "comparison.json").write_text(json.dumps({"baseline": str(baseline), **compare_runs(before, cv)}, indent=2))
    if trials is not None:
        (run / "tuning_trials.json").write_text(json.dumps(trials, indent=2))
    gain, split = model.importance()
    order = np.argsort(-gain)
    (run / "feature_importance.csv").write_text(
        "feature,gain,split\n" + "\n".join(f"{ds.features[i]},{gain[i]:.4f},{int(split[i])}" for i in order))
    manifest = {"kind": "single_image", "backend": backend.name, "model_file": model_file,
                "features": ds.features, "classes": cfg.classes.names, "nodata": cfg.classes.nodata,
                "config_hash": cfg.hash(), "year": year, "train_tiles": train_tiles,
                "n_hand_labelled": hand_n, "sample_table": samples.name, "n_samples": int(len(ds.y)),
                "n_rounds": rounds, "params": params, "tuned": trials is not None,
                "versions": {backend.name: backend.version(), "numpy": np.__version__,
                             "python": platform.python_version()},
                "created": datetime.now(timezone.utc).isoformat()}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("run written to %s (CV mean macroF1=%.3f)", run, cv["mean_macro_f1"])
    return run
