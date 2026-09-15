"""Train, evaluate, persist — the training half of the ``train/infer`` stage.

Consumes the training matrix assembled in Phase 4 (``lcn.training_data``) and
produces a persisted XGBoost model that Phase 6 inference reloads.

Contract (see PRD / plan Phase 5):
  * Model: XGBoost ``multi:softprob``, ``num_class=4``.
  * Split by **MGRS tile group** — GroupShuffleSplit keyed on the tile id, so
    spatially-correlated chips from one tile never straddle train and test and
    inflate the score. Never a random pixel/chip split.
  * **Inverse-frequency class weighting** via per-row ``sample_weight``, so the
    dominant "Other" class doesn't drown rare Water / Human Made pixels.
  * Report **macro-F1, per-class precision/recall, and a confusion matrix** —
    plain accuracy hides failure on the rare classes and is not reported alone.
  * Persist the model **together with** the feature ordering and the
    preprocessing constants, so inference reproduces training byte-for-byte.

The persisted artifact is a directory (default ``data/model``) holding:
  * ``model.json``  — the XGBoost booster (native format), and
  * ``metadata.json`` — feature names/order, target names, and the reflectance
    harmonization + validity constants pulled from ``lcn.composite`` / ``lcn.labels``.
``load_model`` reloads both and checks the feature contract still matches.
"""

from __future__ import annotations

import json
import os

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

from . import composite
from . import labels as lbl

MODEL_FILENAME = "model.json"
METADATA_FILENAME = "metadata.json"

DEFAULT_TEST_SIZE = 0.25
DEFAULT_RANDOM_STATE = 42
DEFAULT_NUM_ROUNDS = 400

# A sensible default XGBoost configuration (hyperparameter search is out of scope).
# The native Booster API is used (not the sklearn wrapper) precisely so that
# ``num_class`` stays pinned at 4 even when a train fold — or the whole scoped
# validation download — is missing some of the rare classes. The sklearn wrapper
# infers num_class from the labels present and would silently break the fixed
# 4-class contract (and thus train/inference parity) whenever a class is absent.
DEFAULT_XGB_PARAMS = dict(
    objective="multi:softprob",
    num_class=lbl.N_TARGET_CLASSES,
    max_depth=6,
    eta=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="mlogloss",
)


def inverse_frequency_weights(y: np.ndarray, n_classes: int = lbl.N_TARGET_CLASSES) -> np.ndarray:
    """Per-row sample weight = inverse of the row's class frequency, mean-normalized.

    Classes absent from ``y`` contribute no rows, so they never appear here; a
    class present once gets a large weight, a dominant class a small one. The
    weights are scaled to mean 1 so the effective dataset size is unchanged.
    """
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    freq = counts / max(counts.sum(), 1.0)
    # inverse frequency, guarding classes with zero rows (weight 0, they're absent)
    inv = np.where(counts > 0, 1.0 / np.where(freq > 0, freq, 1.0), 0.0)
    w = inv[y]
    return (w / w.mean()).astype(np.float32)


def group_split(groups: np.ndarray, test_size: float, random_state: int):
    """Train/test row indices split by group (MGRS tile), no tile in both sides.

    Falls back to a plain random split only when there is a single group — a
    degenerate case (e.g. a one-tile validation download) where a group split is
    impossible; the caller is warned so the score is read with that caveat.
    """
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        rng = np.random.default_rng(random_state)
        n = groups.shape[0]
        perm = rng.permutation(n)
        n_test = max(1, int(round(n * test_size)))
        test_idx = np.sort(perm[:n_test])
        train_idx = np.sort(perm[n_test:])
        return train_idx, test_idx, True

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(np.zeros(len(groups)), groups=groups))
    return train_idx, test_idx, False


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, target_names) -> dict:
    """Compute macro-F1, per-class precision/recall/F1, and the confusion matrix."""
    all_labels = list(range(len(target_names)))
    macro_f1 = f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)
    report = classification_report(
        y_true,
        y_pred,
        labels=all_labels,
        target_names=list(target_names),
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=all_labels)
    return {"macro_f1": float(macro_f1), "report": report, "confusion_matrix": cm}


def print_evaluation(metrics: dict, target_names) -> None:
    """Human-readable dump of the evaluation contract (never accuracy alone)."""
    print(f"\nmacro-F1: {metrics['macro_f1']:.4f}")
    print("\nper-class precision / recall / f1 / support:")
    rep = metrics["report"]
    for name in target_names:
        row = rep.get(name)
        if row is None:
            continue
        print(
            f"  {name:<12} "
            f"P={row['precision']:.3f}  R={row['recall']:.3f}  "
            f"F1={row['f1-score']:.3f}  n={int(row['support'])}"
        )
    print("\nconfusion matrix (rows = true, cols = pred):")
    header = "           " + "".join(f"{n[:8]:>10}" for n in target_names)
    print(header)
    cm = metrics["confusion_matrix"]
    for i, name in enumerate(target_names):
        cells = "".join(f"{int(v):>10}" for v in cm[i])
        print(f"  {name[:8]:<8} {cells}")


def train(
    dataset_path: str = "data/training_matrix.npz",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    xgb_params: dict | None = None,
    verbose: bool = True,
):
    """Train + evaluate an XGBoost classifier on the Phase 4 training matrix.

    Returns ``(model, metrics, metadata)``. Does not write anything to disk;
    call :func:`save_model` with the returned pieces to persist.
    """
    data = np.load(dataset_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int32)
    groups = data["groups"]
    feature_names = [str(s) for s in data["feature_names"]]
    target_names = [str(s) for s in data["target_names"]]

    if X.shape[0] == 0:
        raise ValueError(f"{dataset_path} has no rows — nothing to train on")
    if feature_names != list(composite.FEATURE_NAMES):
        raise ValueError(
            f"feature order in dataset {feature_names} != composite contract "
            f"{list(composite.FEATURE_NAMES)}"
        )

    present = np.unique(y)
    if verbose:
        counts = np.bincount(y, minlength=len(target_names))
        print(f"Loaded {X.shape[0]} rows, {X.shape[1]} features from {dataset_path}")
        for cid, name in enumerate(target_names):
            print(f"  {cid} {name:<12} {int(counts[cid])}")
    if present.size < 2:
        print(
            f"\n! only class {present.tolist()} is present — the model cannot learn "
            "a real decision boundary. Train once the download covers multiple "
            "classes; proceeding so the pipeline is exercised end to end."
        )

    train_idx, test_idx, degenerate_split = group_split(groups, test_size, random_state)
    if verbose:
        if degenerate_split:
            print(
                f"\n! single tile group ({np.unique(groups).tolist()}) — falling back to a "
                "random split; grouped CV needs >=2 tiles. Scores are optimistic."
            )
        else:
            tr_g = sorted(set(groups[train_idx].tolist()))
            te_g = sorted(set(groups[test_idx].tolist()))
            print(f"\nGroup split by MGRS tile:")
            print(f"  train tiles ({len(tr_g)}): {tr_g}")
            print(f"  test  tiles ({len(te_g)}): {te_g}")
            assert not (set(tr_g) & set(te_g)), "tile leaked across train/test"

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    w_tr = inverse_frequency_weights(y_tr, len(target_names))

    params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}
    params["num_class"] = len(target_names)
    dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, feature_names=feature_names)
    dtest = xgb.DMatrix(X_te, label=y_te, feature_names=feature_names)
    model = xgb.train(params, dtrain, num_boost_round=num_rounds)

    y_pred = model.predict(dtest).argmax(axis=1).astype(np.int32)
    metrics = evaluate(y_te, y_pred, target_names)
    if verbose:
        print_evaluation(metrics, target_names)

    metadata = build_metadata(
        feature_names=feature_names,
        target_names=target_names,
        purity_threshold=float(data["purity_threshold"]),
        n_train=int(X_tr.shape[0]),
        n_test=int(X_te.shape[0]),
        macro_f1=metrics["macro_f1"],
        grouped_split=not degenerate_split,
        xgb_params=params,
        num_rounds=num_rounds,
    )
    return model, metrics, metadata


def build_metadata(**overrides) -> dict:
    """The reproducibility contract stored alongside the model.

    Captures the exact feature ordering and every preprocessing constant so
    Phase 6 inference builds byte-for-byte identical features.
    """
    meta = {
        "feature_names": list(composite.FEATURE_NAMES),
        "n_features": composite.N_FEATURES,
        "target_names": list(lbl.TARGET_NAMES),
        "num_class": lbl.N_TARGET_CLASSES,
        "preprocessing": {
            "reflectance_scale": float(composite.REFLECTANCE_SCALE),
            "boa_offset": float(composite.BOA_OFFSET),
            "scl_keep": [int(v) for v in sorted(composite.SCL_KEEP)],
            "target_resolution": float(composite.DEFAULT_TARGET_RESOLUTION),
            "temporal_reduction": "median",
        },
        "nodata": int(lbl.TARGET_NODATA),
    }
    meta.update(overrides)
    return meta


def save_model(model, metadata: dict, model_dir: str = "data/model") -> str:
    """Persist the booster + metadata to ``model_dir``. Returns the directory."""
    os.makedirs(model_dir, exist_ok=True)
    model.save_model(os.path.join(model_dir, MODEL_FILENAME))
    with open(os.path.join(model_dir, METADATA_FILENAME), "w") as f:
        json.dump(metadata, f, indent=2)
    return model_dir


def load_model(model_dir: str = "data/model"):
    """Reload a persisted ``(model, metadata)`` and verify the feature contract."""
    with open(os.path.join(model_dir, METADATA_FILENAME)) as f:
        metadata = json.load(f)
    if metadata.get("feature_names") != list(composite.FEATURE_NAMES):
        raise ValueError(
            f"persisted feature order {metadata.get('feature_names')} != current "
            f"composite contract {list(composite.FEATURE_NAMES)}; refusing to load"
        )
    model = xgb.Booster()
    model.load_model(os.path.join(model_dir, MODEL_FILENAME))
    return model, metadata


if __name__ == "__main__":
    import sys

    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "data/training_matrix.npz"
    model_dir = sys.argv[2] if len(sys.argv) > 2 else "data/model"

    model, metrics, metadata = train(dataset_path)
    out = save_model(model, metadata, model_dir)
    print(f"\nWrote model + metadata to {out}/")
