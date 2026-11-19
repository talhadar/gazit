"""v2 file locations; everything lives under v2-specific names so v1 outputs are never touched."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from landcover.config import Config
from landcover.paths import runs_dir


def samples_dir() -> Path:
    """Where v2 samples live: ``v2/samples`` (override with LANDCOVER_V2_SAMPLES)."""
    return Path(os.environ.get("LANDCOVER_V2_SAMPLES", "v2/samples"))


def sample_part_path(tile: str, year: int, key: str) -> Path:
    return samples_dir() / "parts" / f"{tile}_{year}_{key}.parquet"


def sample_table_path(year: int, key: str) -> Path:
    return samples_dir() / f"samples_{year}_{key}.parquet"


def new_run_dir(cfg: Config) -> Path:
    base = f"v2_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{cfg.hash()[:8]}"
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


def new_builtup_run_dir(key: str) -> Path:
    """Stage-2 run directory: ``v2b_<utc time>_<sample key>`` (stage-1 runs are ``v2_...``)."""
    base = f"v2b_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{key[:8]}"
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


def builtup_fraction_path(tile: str, year: int) -> Path:
    """Per-pixel building-footprint area fraction (float32) on the tile's 10 m grid."""
    from landcover.paths import labels_dir
    return labels_dir(tile) / f"{tile}_{year}_builtup_fraction.tif"


def builtup_label_path(tile: str, year: int) -> Path:
    """uint8, band 1 = 3-state label (1 building, 0 other human-made, 255 unlabelled), band 2 = infrastructure mask."""
    from landcover.paths import labels_dir
    return labels_dir(tile) / f"{tile}_{year}_builtup_label.tif"


def builtup_sample_part_path(tile: str, year: int, key: str) -> Path:
    return samples_dir() / "builtup" / "parts" / f"{tile}_{year}_{key}.parquet"


def builtup_sample_table_path(year: int, key: str) -> Path:
    return samples_dir() / "builtup" / f"samples_{year}_{key}.parquet"
