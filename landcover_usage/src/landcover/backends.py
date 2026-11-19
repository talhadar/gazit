"""Classifier backends (LightGBM, XGBoost) behind one small interface.

Each backend exposes: default params, Optuna search space, fit (with optional early
stopping on a validation set) and a fitted-model wrapper with predict_proba, importance
and save. Manifests are backend-agnostic; only ``backend`` / ``model_file`` differ.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

MAX_ROUNDS, EARLY_STOP = 1500, 50


class FittedModel(Protocol):
    best_iteration: int | None

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...
    def importance(self) -> tuple[np.ndarray, np.ndarray]: ...  # (gain, split count)
    def save(self, run_dir: Path) -> str: ...  # returns model file name


class Backend(Protocol):
    name: str
    default_params: dict[str, Any]

    def full_params(self, user: dict, n_classes: int, seed: int) -> dict: ...
    def suggest(self, trial) -> dict: ...
    def fit(self, params: dict, X, y, Xv=None, yv=None, rounds: int = MAX_ROUNDS) -> FittedModel: ...
    def load(self, run_dir: Path, model_file: str, n_threads: int = 0) -> FittedModel: ...
    def version(self) -> str: ...


# ---------------------------------------------------------------- LightGBM
@dataclass
class _LgbFitted:
    booster: Any
    best_iteration: int | None
    n_threads: int = 0

    def predict_proba(self, X):
        return self.booster.predict(X, num_iteration=self.best_iteration, num_threads=self.n_threads)

    def importance(self):
        return (self.booster.feature_importance("gain"), self.booster.feature_importance("split"))

    def save(self, run_dir: Path) -> str:
        self.booster.save_model(str(run_dir / "model.txt"))
        return "model.txt"


class LightGBMBackend:
    name = "lightgbm"
    default_params = {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 50,
                      "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
                      "lambda_l2": 1.0}

    def full_params(self, user, n_classes, seed):
        p = {**self.default_params, **user}
        p.update(objective="multiclass", num_class=n_classes, metric="multi_logloss",
                 seed=seed, verbose=-1)
        return p

    def suggest(self, trial):
        return {"num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "bagging_freq": 1,
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True)}

    def fit(self, params, X, y, Xv=None, yv=None, rounds=MAX_ROUNDS):
        import lightgbm as lgb
        train = lgb.Dataset(X, y)
        if Xv is None:
            return _LgbFitted(lgb.train(params, train, num_boost_round=rounds), None)
        b = lgb.train(params, train, num_boost_round=rounds, valid_sets=[lgb.Dataset(Xv, yv)],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        return _LgbFitted(b, int(b.best_iteration))

    def load(self, run_dir: Path, model_file: str, n_threads: int = 0):
        import lightgbm as lgb
        return _LgbFitted(lgb.Booster(model_file=str(run_dir / model_file)), None, n_threads)

    def version(self):
        import lightgbm
        return lightgbm.__version__


# ---------------------------------------------------------------- XGBoost
@dataclass
class _XgbFitted:
    booster: Any
    best_iteration: int | None
    n_features: int

    def predict_proba(self, X):
        import xgboost as xgb
        rng = (0, self.best_iteration) if self.best_iteration else (0, 0)
        return self.booster.predict(xgb.DMatrix(X), iteration_range=rng)

    def importance(self):
        names = [f"f{i}" for i in range(self.n_features)]
        gain = self.booster.get_score(importance_type="total_gain")
        split = self.booster.get_score(importance_type="weight")
        return (np.array([gain.get(n, 0.0) for n in names]),
                np.array([split.get(n, 0) for n in names]))

    def save(self, run_dir: Path) -> str:
        self.booster.save_model(str(run_dir / "model.json"))
        return "model.json"


class XGBoostBackend:
    name = "xgboost"
    # Same defaults in spirit as the LightGBM ones; XGBoost's early stopping reports
    # best_iteration as 0-based, so iteration counts are +1 below.
    default_params = {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 5,
                      "colsample_bytree": 0.8, "subsample": 0.8, "reg_lambda": 1.0}

    def full_params(self, user, n_classes, seed):
        p = {**self.default_params, **user}
        p.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss",
                 tree_method="hist", seed=seed, verbosity=0)
        return p

    def suggest(self, trial):
        return {"max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True)}

    def fit(self, params, X, y, Xv=None, yv=None, rounds=MAX_ROUNDS):
        import xgboost as xgb
        dtrain = xgb.DMatrix(X, label=y)
        nf = X.shape[1]
        if Xv is None:
            return _XgbFitted(xgb.train(params, dtrain, num_boost_round=rounds), None, nf)
        b = xgb.train(params, dtrain, num_boost_round=rounds,
                      evals=[(xgb.DMatrix(Xv, label=yv), "val")],
                      early_stopping_rounds=EARLY_STOP, verbose_eval=False)
        return _XgbFitted(b, int(b.best_iteration) + 1, nf)

    def load(self, run_dir: Path, model_file: str, n_threads: int = 0):
        import xgboost as xgb
        b = xgb.Booster(model_file=str(run_dir / model_file))
        b.set_param({"nthread": n_threads or -1})
        return _XgbFitted(b, None, int(b.num_features()))

    def version(self):
        import xgboost
        return xgboost.__version__


def get_backend(name: str) -> Backend:
    try:
        return {"lightgbm": LightGBMBackend, "xgboost": XGBoostBackend}[name]()
    except KeyError:
        raise ValueError(f"unknown backend {name!r}") from None
