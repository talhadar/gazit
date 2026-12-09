"""Artifact layout. Every artifact is addressed by a ``Ref`` into the configured storage.

The storage config is selected with ``--storage`` / ``LANDCOVER_V3_STORAGE`` (also read from ``.env``),
never with v1/v2's variable. With neither, v3 uses its own default: everything local under ``v3/data``.
v3 refuses any storage that would write into gazit's own ``data`` folder or the ``landcover_usage`` project.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .storage import KINDS, STORAGE_ENV, Ref, StorageConfig, load_storage
from .storage.config import LocalBackendSpec

V3_ROOT = Path(__file__).resolve().parents[2]          # the v3 project folder
DEFAULT_DATA_ROOT = V3_ROOT / "data"
DEFAULT_CACHE_ROOT = V3_ROOT / ".cache" / "landcover_v3"
LEGACY_DATA_ROOT = (V3_ROOT.parent / "data").resolve()            # gazit's existing data folder (v1/v2/UI)
LEGACY_PROJECT = "landcover_usage"


class ForbiddenStorage(RuntimeError):
    pass


def default_storage() -> StorageConfig:
    """All artifacts on one local backend under ``v3/data``."""
    return StorageConfig.model_validate({
        "backends": {"disk": {"type": "local", "root": DEFAULT_DATA_ROOT}},
        "artifacts": {k: "disk" for k in KINDS},
        "cache_root": DEFAULT_CACHE_ROOT,
    })


def _forbidden(root: Path) -> bool:
    root = root.resolve()
    return root == LEGACY_DATA_ROOT or LEGACY_DATA_ROOT in root.parents or LEGACY_PROJECT in root.parts


def check_allowed(cfg: StorageConfig) -> StorageConfig:
    """Fail if a local backend or the cache would put v3 artifacts into the old data folder or landcover_usage."""
    places = {f"backend {n!r}": be.root for n, be in cfg.backends.items() if isinstance(be, LocalBackendSpec)}
    places["cache_root"] = cfg.resolved_cache_root
    for what, root in places.items():
        if _forbidden(root):
            raise ForbiddenStorage(
                f"{what} ({root.resolve()}) is inside gazit's existing data folder or {LEGACY_PROJECT}; "
                "v3 keeps its own data (default: v3/data)")
    return cfg


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int) -> StorageConfig:
    return check_allowed(load_storage(path))


def storage() -> StorageConfig:
    """The active storage config: ``LANDCOVER_V3_STORAGE`` if set, else v3's own local default."""
    path = os.environ.get(STORAGE_ENV)
    if not path:
        load_dotenv(find_dotenv(usecwd=True), override=False)
        path = os.environ.get(STORAGE_ENV)
    if not path:
        return check_allowed(default_storage())
    p = Path(path).expanduser()
    return _load(str(p), p.stat().st_mtime_ns if p.is_file() else 0)


def artifact(kind: str, key: str = "") -> Ref:
    return storage().ref(kind, key)


def scene_table_path(tile: str, year: int) -> Ref:
    return artifact("scenes", f"{tile}_{year}.json")


def raw_dir() -> Path:
    """Always-local cache area for raw CDSE band downloads."""
    return storage().resolved_cache_root / "raw"


def raw_path(product_id: str, band: str) -> Path:
    return raw_dir() / product_id / f"{band}.jp2"


def composite_path(tile: str, year: int, month: int) -> Ref:
    return artifact("composites", f"{tile}/{tile}_{year}{month:02d}.tif")


def composite_stats_path(tile: str, year: int, month: int) -> Ref:
    return composite_path(tile, year, month).with_suffix(".stats.json")


def composite_water_path(tile: str, year: int, month: int) -> Ref:
    """SCL water-share sidecar: 2 float32 bands (water_share, valid_obs) on the composite's grid."""
    return composite_path(tile, year, month).with_suffix(".water.tif")


def osm_extract_path(region: str, date: str) -> Ref:
    """The pinned Geofabrik extract of ``region`` (e.g. ``asia/jordan``) for ``date`` (YYYY-MM-DD)."""
    name = region.rsplit("/", 1)[-1]
    return artifact("osm", f"extracts/{name}-{date}.osm.pbf")


def osm_extract_manifest_path(region: str, date: str) -> Ref:
    """Date, URL, size and checksums recorded when the extract was downloaded."""
    return osm_extract_path(region, date).with_suffix(".json")


def osm_features_path(tile: str, group: str, key: str) -> Ref:
    """Per-tile cache of the OSM features of ``group`` (clipped to the tile); ``key`` fingerprints the inputs."""
    return artifact("osm", f"features/{tile}/{group}-{key}.json")


def label_path(tile: str) -> Ref:
    """Static label raster: band 1 = class (see ``labels``), bands 2-6 = building, other_human_made, agricultural, OSM water/sea, other coverage in percent."""
    return artifact("labels", f"{tile}/{tile}_labels.tif")


def label_meta_path(tile: str) -> Ref:
    return label_path(tile).with_suffix(".json")


def label_preview_path(tile: str) -> Ref:
    return label_path(tile).with_suffix(".preview.png")


def label_report_path(suffix: str = ".json") -> Ref:
    """The label coverage report (``.json`` machine-readable, ``.md`` human-readable)."""
    return artifact("labels", f"report/label_report{suffix}")


def label_report_preview_path(tile: str, n: int) -> Ref:
    """Preview of the tile's ``n``-th most class-diverse window (imagery | labels | fractions | SCL water share)."""
    return artifact("labels", f"report/{tile}/{tile}_window{n}.png")


def sample_dir(key: str) -> Ref:
    """One sample set: ``rows.parquet`` (identity + label), ``<mode>.parquet`` (features per mode), ``manifest.json``."""
    return artifact("samples", key)


def sample_part_path(key: str, tile: str) -> Ref:
    return artifact("samples", f"{key}/parts/{tile}.parquet")


def prediction_path(run: str, tile: str, year: int, month: int) -> Ref:
    return artifact("predictions", f"{run}/{tile}/{tile}_{year}{month:02d}.tif")


def prediction_meta_path(run: str, tile: str, year: int, month: int) -> Ref:
    """Sidecar of a prediction: the lag months a seasonal map (or the months a yearly map) actually used."""
    return artifact("predictions", f"{run}/{tile}/{tile}_{year}{month:02d}.json")


def evaluation_path(run: str, suffix: str = ".json") -> Ref:
    """The holdout evaluation of a run (``.json`` machine-readable, ``.md`` human-readable)."""
    return artifact("runs", f"{run}/evaluation{suffix}")
