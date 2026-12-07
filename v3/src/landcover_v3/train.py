"""LightGBM multiclass training on a sample set; one model per mode, fixed seed, with a run manifest."""
from __future__ import annotations

import logging
import platform
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from .config import Config
from .features import feature_names
from .paths import sample_dir
from .report import CLASS_NAMES
from .runs import allocate_run, publish_run, staging_dir, utc_stamp
from .sample import ROWS_FILE
from .storage import Ref

log = logging.getLogger("landcover_v3.train")
MODEL_FILE = "model.txt"
N_CLASSES = len(CLASS_NAMES)


def lgb_params(cfg: Config) -> dict:
    return {**cfg.model.params, "objective": "multiclass", "num_class": N_CLASSES, "seed": cfg.sampling.seed,
            "deterministic": True, "force_row_wise": True, "num_threads": 1, "verbosity": -1}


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


def train_model(cfg: Config, key: str, mode: str = "single") -> Ref:
    """Train on the sample set ``key``; returns the run folder (model + manifest)."""
    X, y, samples = load_samples(key, mode)
    params = lgb_params(cfg)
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
            "config_hash": cfg.hash(), "train_tiles": samples["tiles"],
            "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "python": platform.python_version()},
            "created": datetime.now(timezone.utc).isoformat()}
        run = allocate_run(f"{utc_stamp()}_{mode}_{cfg.hash()[:8]}")
        publish_run(run, st, manifest)
    log.info("run written to %s", run)
    return run
