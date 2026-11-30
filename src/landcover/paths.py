"""Artifact layout. Every artifact is addressed by a ``Ref`` into the configured storage
(``storage.yaml``, selected with ``--storage`` / ``LANDCOVER_STORAGE``); only raw band downloads
and other caches are plain local paths, under the storage config's cache root."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .storage import STORAGE_ENV, Ref, StorageConfig, as_ref, load_storage


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int) -> StorageConfig:
    return load_storage(path)


def storage() -> StorageConfig:
    """The active storage config (fails fast when none is configured)."""
    path = os.environ.get(STORAGE_ENV)
    if not path:
        load_dotenv(find_dotenv(usecwd=True), override=False)
        path = os.environ.get(STORAGE_ENV)
    if not path:
        return load_storage()  # raises StorageNotConfigured with the helpful message
    p = Path(path).expanduser()
    return _load(str(p), p.stat().st_mtime_ns if p.is_file() else 0)


def location(loc: "Ref | str | Path") -> Ref:
    """A user-supplied input location (local path, ``file://`` or ``s3://`` URI) as a Ref."""
    return as_ref(loc, storage())


def artifact(kind: str, key: str = "") -> Ref:
    return storage().ref(kind, key)


def local_dir(kind: str) -> Path | None:
    """The folder of a kind on a local backend, or None when it lives elsewhere (S3)."""
    return artifact(kind).local_path()


LAND_MASK_NAME = "land.parquet"


def land_mask_path() -> Ref:
    """The land mask (parquet of land polygons), under the ``land`` kind."""
    return artifact("land", LAND_MASK_NAME)


def land_mask_extent_path() -> Ref:
    """The sidecar JSON holding the mask's covered bounding box."""
    return land_mask_path().with_suffix(".json")


def scene_table_path(tile: str, year: int) -> Ref:
    return artifact("scenes", f"{tile}_{year}.json")


def raw_dir() -> Path:
    """Always-local cache area for raw CDSE band downloads."""
    return storage().resolved_cache_root / "raw"


def raw_path(product_id: str, band: str) -> Path:
    return raw_dir() / product_id / f"{band}.jp2"


Window = tuple[int, int, int, int]  # (col, row, width, height) in 10 m pixels of the tile


def composite_path(tile: str, year: int, month: int, window: Window | None = None,
                   plain_name: bool = False) -> Ref:
    """Full-tile composite, or (with ``window``) the cropped one under a distinct name
    (``_win...`` suffix, unless ``plain_name`` keeps the plain ``<tile>_YYYYMM.tif`` name)."""
    suffix = "" if window is None or plain_name else "_win{}_{}_{}x{}".format(*window)
    return artifact("composites", f"{tile}/{tile}_{year}{month:02d}{suffix}.tif")


def composite_stats_path(tile: str, year: int, month: int, window: Window | None = None,
                         plain_name: bool = False) -> Ref:
    return composite_path(tile, year, month, window, plain_name).with_suffix(".stats.json")


def jobs_dir() -> Ref:
    return artifact("jobs")


def labels_dir(tile: str) -> Ref:
    return artifact("labels", tile)


def label_path(tile: str, year: int) -> Ref:
    return labels_dir(tile) / f"{tile}_{year}_label.tif"


def label_codes_path(tile: str, year: int) -> Ref:
    return labels_dir(tile) / f"{tile}_{year}_codes.tif"


def hand_label_path(tile: str, year: int) -> Ref:
    return labels_dir(tile) / f"{tile}_{year}_hand.tif"


def samples_dir() -> Ref:
    return artifact("samples")


def sample_part_path(tile: str, year: int, key: str) -> Ref:
    return samples_dir() / f"parts/{tile}_{year}_{key}.parquet"


def sample_table_path(year: int, key: str) -> Ref:
    return samples_dir() / f"samples_{year}_{key}.parquet"


def runs_dir() -> Ref:
    return artifact("runs")


def _period(year: int, month: int | None) -> str:
    """'2021' for an annual prediction, '202103' for the 12 months ending at March 2021."""
    return str(year) if month is None else f"{year}{month:02d}"


def _rid(run) -> str:
    """The run id of a run ref / id / path."""
    return run.name if isinstance(run, Ref) else Path(str(run)).name


def predictions_dir(run) -> Ref:
    """``predictions/<run_id>`` (v1 annual / monthly maps; v2 uses ``single/`` and ``refined/`` below it)."""
    return artifact("predictions", _rid(run))


def prediction_path(run, tile: str, year: int, month: int | None = None) -> Ref:
    return predictions_dir(run) / f"{tile}_{_period(year, month)}_class.tif"


def probability_path(run, tile: str, year: int, month: int | None = None) -> Ref:
    return predictions_dir(run) / f"{tile}_{_period(year, month)}_proba.tif"


def confidence_path(run, tile: str, year: int, month: int | None = None) -> Ref:
    return predictions_dir(run) / f"{tile}_{_period(year, month)}_confidence.tif"
