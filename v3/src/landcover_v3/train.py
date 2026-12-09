"""LightGBM multiclass training on a sample set; one model per mode, fixed seed, with a run manifest."""
from __future__ import annotations

import logging
import platform
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from .config import Config
from .features import drop_lags, enough_months, feature_names
from .paths import sample_dir
from .report import CLASS_NAMES
from .runs import allocate_run, publish_run, staging_dir, utc_stamp
from .sample import ROWS_FILE
from .storage import Ref

log = logging.getLogger("landcover_v3.train")
MODEL_FILE = "model.txt"
N_CLASSES = len(CLASS_NAMES)


def lgb_params(cfg: Config) -> dict:
    base = {**cfg.model.params, "objective": "multiclass", "num_class": N_CLASSES, "seed": cfg.sampling.seed,
            "verbosity": -1}
    if cfg.model.device == "cpu":         # single thread + row-wise histograms: bit-reproducible
        return {**base, "deterministic": True, "force_row_wise": True, "num_threads": 1}
    # GPU histograms are not bit-reproducible, and the CPU-only reproducibility switches don't apply
    gpu = {"device_type": cfg.model.device}
    if cfg.model.gpu_device_id is not None:
        gpu["gpu_device_id"] = cfg.model.gpu_device_id
    return {**base, **gpu}


def tile_folds(tiles: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, validation) row indices per fold; every tile's rows sit in exactly one validation fold."""
    names = np.unique(tiles)
    n_folds = min(n_folds, len(names))
    if n_folds < 2:
        raise ValueError("tile-grouped CV needs at least 2 training tiles")
    order = np.random.default_rng(seed).permutation(names)
    folds = []
    for i in range(n_folds):
        val = np.isin(tiles, order[i::n_folds])
        folds.append((np.flatnonzero(~val), np.flatnonzero(val)))
    return folds


def tune_params(cfg: Config, X: np.ndarray, y: np.ndarray, tiles: np.ndarray) -> tuple[dict, dict]:
    """Optuna search (seeded TPE) minimising tile-grouped CV multi_logloss; returns (best params, record)."""
    import optuna

    folds = tile_folds(tiles, cfg.model.cv_folds, cfg.sampling.seed)
    base = lgb_params(cfg)

    def objective(trial: "optuna.Trial") -> float:
        params = {**base,
                  "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
                  "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                  "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 200),
                  "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
                  "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
                  "metric": "multi_logloss"}
        losses = []
        for tr, va in folds:
            evals: dict = {}
            lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=cfg.model.num_rounds,
                      valid_sets=[lgb.Dataset(X[va], y[va])], callbacks=[lgb.record_evaluation(evals)])
            losses.append(evals["valid_0"]["multi_logloss"][-1])
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.sampling.seed))
    study.optimize(objective, n_trials=cfg.model.n_trials)
    record = {"n_trials": cfg.model.n_trials, "folds": len(folds), "best_value": study.best_value,
              "best_params": study.best_params, "metric": "multi_logloss"}
    return {**base, **study.best_params}, record


def class_prior_weights(natural: dict[str, int], sampled: dict[str, int]) -> list[float]:
    """Per-class multipliers (natural / sampled frequency) that move sample-balanced probabilities toward the
    natural class frequencies; classes absent from the samples get weight 0."""
    nat = np.array([natural.get(CLASS_NAMES[c], 0) for c in range(N_CLASSES)], float)
    smp = np.array([sampled.get(CLASS_NAMES[c], 0) for c in range(N_CLASSES)], float)
    if nat.sum() == 0 or smp.sum() == 0:
        raise ValueError("cannot derive class priors from empty counts")
    w = np.where(smp > 0, (nat / nat.sum()) / np.where(smp > 0, smp / smp.sum(), 1), 0.0)
    return [float(x) for x in w]


def correct_priors(proba: np.ndarray, weights: list[float] | np.ndarray) -> np.ndarray:
    """Reweight class probabilities (rows) by ``weights`` and renormalise."""
    q = proba * np.asarray(weights, float)
    return q / q.sum(axis=1, keepdims=True)


def load_samples(key: str, mode: str) -> tuple[np.ndarray, np.ndarray, dict]:
    folder = sample_dir(key)
    manifest = (folder / "manifest.json").read_json()
    with (folder / ROWS_FILE).read() as p:
        y = pq.read_table(p, columns=["label"])["label"].to_numpy().astype(int)
    with (folder / f"{mode}.parquet").read() as p:
        table = pq.read_table(p)
    names = feature_names(mode)
    if manifest["features"].get(mode) != names:
        raise ValueError(f"sample set {key} was built with a different {mode} feature set; run `sample --force`")
    X = np.column_stack([table[n].to_numpy(zero_copy_only=False) for n in names]).astype(np.float32)
    return X, y, manifest


def sample_tiles(key: str) -> np.ndarray:
    with (sample_dir(key) / ROWS_FILE).read() as p:
        return pq.read_table(p, columns=["tile"])["tile"].to_numpy(zero_copy_only=False).astype(str)


def train_model(cfg: Config, key: str, mode: str = "single") -> Ref:
    """Train on the sample set ``key``; returns the run folder (model + manifest)."""
    X, y, samples = load_samples(key, mode)
    tiles = sample_tiles(key)
    min_months = None
    if mode == "yearly":                  # train only on what inference will predict: >= min_valid_months valid months
        min_months = cfg.model.min_valid_months
        keep = enough_months(X, feature_names(mode), min_months)
        if not keep.all():
            X, y, tiles = X[keep], y[keep], tiles[keep]
            samples = {**samples, "class_counts": {n: int((y == c).sum()) for c, n in CLASS_NAMES.items()}}
        if not len(y):
            raise ValueError(f"no sample has {min_months} valid months; lower model.min_valid_months")
    dropout = cfg.model.lag_dropout if mode == "seasonal" else None
    if dropout:
        X = drop_lags(X, feature_names(mode), dropout, np.random.default_rng([cfg.sampling.seed, 1]))
    params = lgb_params(cfg)
    tuning = None
    if cfg.model.n_trials > 0:
        params, tuning = tune_params(cfg, X, y, tiles)
    prior = None
    if cfg.model.prior_correction:
        from .report import tile_class_counts
        natural: dict[str, int] = {}
        for t in samples["tiles"]:
            for name, n in tile_class_counts(cfg, t).items():
                natural[name] = natural.get(name, 0) + n
        prior = {"natural_counts": natural, "sample_counts": samples["class_counts"],
                 "weights": class_prior_weights(natural, samples["class_counts"])}
    booster = lgb.train(params, lgb.Dataset(X, y, free_raw_data=False), num_boost_round=cfg.model.num_rounds)
    names = feature_names(mode)
    with staging_dir() as st:
        booster.save_model(str(st / MODEL_FILE))
        gain = booster.feature_importance("gain")
        (st / "feature_importance.csv").write_text(
            "feature,gain\n" + "\n".join(f"{names[i]},{gain[i]:.4f}" for i in np.argsort(-gain)))
        manifest = {
            "mode": mode, "model_file": MODEL_FILE, "features": names, "classes": CLASS_NAMES, "nodata": 255,
            "samples": {k: samples[k] for k in ("key", "seed", "per_class_per_tile", "tiles", "months", "n_rows",
                                               "class_counts")},
            "labels": {"fingerprint": samples["label_fingerprint"]},
            "params": params, "num_rounds": cfg.model.num_rounds, "seed": cfg.sampling.seed,
            "tuning": tuning, "prior_correction": prior, "lag_dropout": dropout,
            "min_valid_months": min_months, "n_train_rows": int(len(y)),
            "config_hash": cfg.hash(), "train_tiles": samples["tiles"],
            "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "python": platform.python_version()},
            "created": datetime.now(timezone.utc).isoformat()}
        run = allocate_run(f"{utc_stamp()}_{mode}_{cfg.hash()[:8]}")
        publish_run(run, st, manifest)
    log.info("run written to %s", run)
    return run
