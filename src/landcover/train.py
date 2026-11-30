"""Training: LightGBM/XGBoost multiclass, optional Optuna tuning,, leave-one-tile-out CV, final model on all training tiles.

Writes a versioned run directory with model, manifest, CV metrics and feature importance.
Class balance comes from sampling (no class weights). Held-out tiles are refused.
"""
from __future__ import annotations

import json
import logging
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .backends import get_backend
from .config import Config
from .features import feature_names
from .storage import Ref, as_ref
from .paths import runs_dir, sample_table_path
from .sample import sample_key

log = logging.getLogger("landcover.train")

@dataclass
class Dataset:
    X: np.ndarray  # (n, F) float32
    y: np.ndarray  # (n,) int
    tiles: np.ndarray  # (n,) str
    features: list[str]


def load_dataset(path: Path, cfg: Config) -> Dataset:
    """Read the sample table, enforcing the feature order and the train/holdout split."""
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


def class_metrics(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec, rec = tp / cm.sum(0), tp / cm.sum(1)
        f1 = 2 * prec * rec / (prec + rec)
    clean = lambda a: [None if not np.isfinite(v) else round(float(v), 4) for v in a]  # noqa: E731
    return {"accuracy": round(float(tp.sum() / max(cm.sum(), 1)), 4), "precision": clean(prec),
            "recall": clean(rec), "f1": clean(f1), "macro_f1": round(float(np.nanmean(f1)), 4),
            "confusion_matrix": cm.tolist()}


def cross_validate(ds: Dataset, backend, params: dict, n_classes: int, quiet: bool = False) -> dict:
    """Leave-one-tile-out; the left-out tile also drives early stopping."""
    folds, oof = {}, np.zeros((len(ds.y), n_classes), dtype=np.float32)
    for tile in sorted(set(ds.tiles)):
        te = ds.tiles == tile
        model = backend.fit(params, ds.X[~te], ds.y[~te], ds.X[te], ds.y[te])
        proba = model.predict_proba(ds.X[te])
        oof[te] = proba
        pred = proba.argmax(1)
        m = class_metrics(ds.y[te], pred, n_classes)
        m["best_iteration"] = int(model.best_iteration)
        folds[tile] = m
        if not quiet:
            log.info("LOTO %s: acc=%.3f macroF1=%.3f iters=%d", tile, m["accuracy"], m["macro_f1"],
                     m["best_iteration"])
    f1s = [m["macro_f1"] for m in folds.values()]
    return {"oof_proba": oof, "folds": folds, "mean_accuracy": round(float(np.mean([m["accuracy"] for m in folds.values()])), 4),
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "best_iteration_median": int(np.median([m["best_iteration"] for m in folds.values()]))}


def tune(ds: Dataset, backend, cfg: Config, n_classes: int) -> tuple[dict, list[dict]]:
    """Optuna search maximising mean LOTO macro-F1. Returns (best suggested params, trial log)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = cfg.sampling.seed
    sub = ds
    max_rows = cfg.model.tuning.max_rows
    if 0 < max_rows < len(ds.y):
        # subsample within (tile, class) groups so every LOTO fold keeps all classes
        rng = np.random.default_rng(cfg.model.tuning.seed)
        keys = np.char.add(ds.tiles.astype(str), ds.y.astype(str))
        idx = np.concatenate([g[rng.random(len(g)) < max_rows / len(ds.y)] if len(g) > 1 else g
                              for g in (np.flatnonzero(keys == k) for k in np.unique(keys))])
        idx.sort()
        sub = Dataset(ds.X[idx], ds.y[idx], ds.tiles[idx], ds.features)
        log.info("tuning on %d of %d rows", len(idx), len(ds.y))

    def objective(trial):
        user = {**cfg.model.params, **backend.suggest(trial)}
        cv = cross_validate(sub, backend, backend.full_params(user, n_classes, seed), n_classes, quiet=True)
        log.info("trial %d: macroF1=%.4f", trial.number, cv["mean_macro_f1"])
        return cv["mean_macro_f1"]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.model.tuning.seed))
    study.optimize(objective, n_trials=cfg.model.tuning.n_trials)
    trials = [{"number": t.number, "value": t.value, "params": t.params} for t in study.trials]
    log.info("best trial %d: macroF1=%.4f", study.best_trial.number, study.best_value)
    return {**cfg.model.params, **backend.suggest(_Fixed(study.best_params))}, trials


class _Fixed:
    """Replays a finished study's params through ``backend.suggest``."""
    def __init__(self, params): self.p = params
    def suggest_int(self, name, *a, **k): return self.p[name]
    def suggest_float(self, name, *a, **k): return self.p[name]


def new_run_dir(cfg: Config) -> Path:
    """Fresh directory; never reuses an existing one."""
    base = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{cfg.hash()[:8]}"
    root = runs_dir()
    root.mkdir(parents=True, exist_ok=True)
    for i in range(100):
        d = root / (base if i == 0 else f"{base}_{i}")
        try:
            d.mkdir()
            return d
        except FileExistsError:
            continue
    raise RuntimeError("could not allocate a run directory")


def compare_runs(before: dict, after: dict) -> dict:
    """Before/after LOTO CV metrics (overall, per class F1, per tile). Positive delta = improvement."""
    d = lambda a, b: None if a is None or b is None else round(b - a, 4)  # noqa: E731
    folds = sorted(set(before["folds"]) & set(after["folds"]))
    f1 = lambda cv: np.nanmean([[np.nan if v is None else v for v in m["f1"]] for m in cv["folds"].values()], 0)  # noqa: E731
    out = {"mean_accuracy": {"before": before["mean_accuracy"], "after": after["mean_accuracy"],
                             "delta": d(before["mean_accuracy"], after["mean_accuracy"])},
           "mean_macro_f1": {"before": before["mean_macro_f1"], "after": after["mean_macro_f1"],
                             "delta": d(before["mean_macro_f1"], after["mean_macro_f1"])},
           "per_class_f1": {"before": f1(before).round(4).tolist(), "after": f1(after).round(4).tolist()},
           "per_tile_macro_f1": {t: {"before": before["folds"][t]["macro_f1"], "after": after["folds"][t]["macro_f1"],
                                     "delta": d(before["folds"][t]["macro_f1"], after["folds"][t]["macro_f1"])}
                                 for t in folds}}
    return out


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
    present = set(np.unique(ds.y))
    if present != set(cfg.classes.names):
        raise ValueError(f"classes in samples {sorted(present)} != configured {sorted(cfg.classes.names)}")
    names_in = pq.read_schema(samples).names
    hand_n = (int(pq.read_table(samples, columns=["hand_label_id"])["hand_label_id"].to_numpy().astype(bool).sum())
              if "hand_label_id" in names_in else 0)
    train_tiles = sorted(set(ds.tiles))
    if len(train_tiles) < 2:
        raise ValueError("leave-one-tile-out CV needs at least 2 tiles")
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
    manifest = {"backend": backend.name, "model_file": model_file, "features": ds.features,
                "classes": cfg.classes.names,
                "nodata": cfg.classes.nodata, "config_hash": cfg.hash(), "year": year,
                "train_tiles": train_tiles, "label_sources": ["worldcover", "esri"] + (["hand_labels"] if cfg.hand_labels.path else []),
                "n_hand_labelled": int(hand_n),
                "sample_table": samples.name, "n_samples": int(len(ds.y)), "n_rounds": rounds,
                "params": params, "tuned": trials is not None,
                "best_params": user_params if trials is not None else None,
                "n_trials": len(trials) if trials is not None else 0,
                "versions": {backend.name: backend.version(), "numpy": np.__version__,
                             "python": platform.python_version()},
                "created": datetime.now(timezone.utc).isoformat()}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("run written to %s (CV mean macroF1=%.3f)", run, cv["mean_macro_f1"])
    return run
