"""v2 artifact locations; everything lives under v2-specific names so v1 outputs are never touched.
Samples are under the ``v2_samples`` kind, built-up labels beside the v1 labels (``labels`` kind)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from landcover.config import Config
from landcover.paths import artifact, labels_dir, runs_dir
from landcover.storage import Ref


def samples_dir() -> Ref:
    return artifact("v2_samples")


def sample_part_path(tile: str, year: int, key: str) -> Ref:
    return samples_dir() / f"parts/{tile}_{year}_{key}.parquet"


def sample_table_path(year: int, key: str) -> Ref:
    return samples_dir() / f"samples_{year}_{key}.parquet"


def _new_dir(base: str) -> Path:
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


def new_run_dir(cfg: Config) -> Path:
    return _new_dir(f"v2_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{cfg.hash()[:8]}")


def new_builtup_run_dir(key: str) -> Path:
    """Stage-2 run directory: ``v2b_<utc time>_<sample key>`` (stage-1 runs are ``v2_...``)."""
    return _new_dir(f"v2b_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{key[:8]}")


def builtup_fraction_path(tile: str, year: int) -> Ref:
    """Per-pixel building-footprint area fraction (float32) on the tile's 10 m grid."""
    return labels_dir(tile) / f"{tile}_{year}_builtup_fraction.tif"


def builtup_label_path(tile: str, year: int) -> Ref:
    """uint8, band 1 = 3-state label (1 building, 0 other human-made, 255 unlabelled), band 2 = infrastructure mask."""
    return labels_dir(tile) / f"{tile}_{year}_builtup_label.tif"


def builtup_sample_part_path(tile: str, year: int, key: str) -> Ref:
    return samples_dir() / f"builtup/parts/{tile}_{year}_{key}.parquet"


def builtup_sample_table_path(year: int, key: str) -> Ref:
    return samples_dir() / f"builtup/samples_{year}_{key}.parquet"
