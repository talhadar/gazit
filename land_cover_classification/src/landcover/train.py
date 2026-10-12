"""Trains LightGBM on the pixel table (CPU only) and saves a model bundle."""

from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from landcover.bundle import Bundle, save_bundle
from landcover.classes import CLASS_NAMES, NUM_CLASSES
from landcover.config import Config
from landcover.features import FEATURE_NAMES, FEATURE_VERSION

DEFAULT_PARAMS = {
    "objective": "multiclass",
    "num_class": NUM_CLASSES,
    "device_type": "cpu",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "verbosity": -1,
}


def train_model(cfg: Config, table_path: Path | None = None) -> Bundle:
    table_path = table_path or cfg.table_path
    table = pq.read_table(table_path)
    table_version = (table.schema.metadata or {}).get(b"feature_version", b"").decode()
    if table_version != FEATURE_VERSION:
        raise ValueError(
            f"Pixel table has feature version {table_version!r}, "
            f"but the feature module is {FEATURE_VERSION!r}; rebuild the dataset"
        )

    X = np.column_stack([table.column(n).to_numpy() for n in FEATURE_NAMES]).astype(np.float32)
    y = table.column("label").to_numpy()
    params = {**DEFAULT_PARAMS, **cfg.train_params, "seed": cfg.seed}
    booster = lgb.train(
        params,
        lgb.Dataset(X, label=y, feature_name=list(FEATURE_NAMES)),
        num_boost_round=cfg.num_boost_round,
    )
    return Bundle(
        booster=booster,
        feature_version=FEATURE_VERSION,
        feature_names=list(FEATURE_NAMES),
        class_names=dict(CLASS_NAMES),
        band_layout=list(cfg.band_layout),
        invalid_scl=list(cfg.invalid_scl),
        training={
            "table": str(table_path),
            "rows": len(y),
            "rows_per_class": {CLASS_NAMES[k]: v for k, v in sorted(Counter(y.tolist()).items())},
            "params": params,
            "num_boost_round": cfg.num_boost_round,
        },
    )


def train(cfg: Config) -> Bundle:
    bundle = train_model(cfg)
    save_bundle(bundle, cfg.model_path)
    return bundle
