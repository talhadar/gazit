"""Filesystem layout. The data root is git-ignored and overridable via LANDCOVER_DATA."""
from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("LANDCOVER_DATA", "data"))


def scene_table_path(tile: str, year: int) -> Path:
    return data_dir() / "scenes" / f"{tile}_{year}.json"


def raw_dir() -> Path:
    return data_dir() / "raw"


def raw_path(product_id: str, band: str) -> Path:
    return raw_dir() / product_id / f"{band}.jp2"


Window = tuple[int, int, int, int]  # (col, row, width, height) in 10 m pixels of the tile


def composite_path(tile: str, year: int, month: int, window: Window | None = None,
                   plain_name: bool = False) -> Path:
    """Full-tile composite, or (with ``window``) the cropped one under a distinct name
    (``_win...`` suffix, unless ``plain_name`` keeps the plain ``<tile>_YYYYMM.tif`` name)."""
    suffix = "" if window is None or plain_name else "_win{}_{}_{}x{}".format(*window)
    return data_dir() / "composites" / tile / f"{tile}_{year}{month:02d}{suffix}.tif"


def composite_stats_path(tile: str, year: int, month: int, window: Window | None = None,
                         plain_name: bool = False) -> Path:
    return composite_path(tile, year, month, window, plain_name).with_suffix(".stats.json")


def jobs_dir() -> Path:
    return data_dir() / "jobs"


def labels_dir(tile: str) -> Path:
    return data_dir() / "labels" / tile


def label_path(tile: str, year: int) -> Path:
    return labels_dir(tile) / f"{tile}_{year}_label.tif"


def label_codes_path(tile: str, year: int) -> Path:
    return labels_dir(tile) / f"{tile}_{year}_codes.tif"


def hand_label_path(tile: str, year: int) -> Path:
    return labels_dir(tile) / f"{tile}_{year}_hand.tif"


def samples_dir() -> Path:
    return data_dir() / "samples"


def sample_part_path(tile: str, year: int, key: str) -> Path:
    return samples_dir() / "parts" / f"{tile}_{year}_{key}.parquet"


def sample_table_path(year: int, key: str) -> Path:
    return samples_dir() / f"samples_{year}_{key}.parquet"


def runs_dir() -> Path:
    return Path(os.environ.get("LANDCOVER_RUNS", "runs"))


def _period(year: int, month: int | None) -> str:
    """'2021' for an annual prediction, '202103' for the 12 months ending at March 2021."""
    return str(year) if month is None else f"{year}{month:02d}"


def prediction_path(run_dir: Path, tile: str, year: int, month: int | None = None) -> Path:
    return Path(run_dir) / "predictions" / f"{tile}_{_period(year, month)}_class.tif"


def probability_path(run_dir: Path, tile: str, year: int, month: int | None = None) -> Path:
    return Path(run_dir) / "predictions" / f"{tile}_{_period(year, month)}_proba.tif"


def confidence_path(run_dir: Path, tile: str, year: int, month: int | None = None) -> Path:
    return Path(run_dir) / "predictions" / f"{tile}_{_period(year, month)}_confidence.tif"
