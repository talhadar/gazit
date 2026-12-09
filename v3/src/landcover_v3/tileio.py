"""Block-wise composite reading and feature extraction shared by sampling and prediction."""
from __future__ import annotations

from typing import Iterator

from contextlib import ExitStack

import numpy as np
import rasterio
from rasterio.windows import Window

from .features import (HALO, LAGS, QUALITY_NODATA, feature_names, lag_point_features, seasonal_features,
                       seasonal_names, series_features, single_features, yearly_features, yearly_names)

BLOCK = 512


def read_padded(ds, row0: int, col0: int, h: int, w: int, halo: int = HALO) -> np.ndarray:
    """``(7, h + 2 halo, w + 2 halo)`` int16 around the block; beyond the tile edge it is zero with quality = nodata."""
    out = np.zeros((7, h + 2 * halo, w + 2 * halo), np.int16)
    out[6] = QUALITY_NODATA
    r0, c0 = max(row0 - halo, 0), max(col0 - halo, 0)
    r1, c1 = min(row0 + h + halo, ds.height), min(col0 + w + halo, ds.width)
    out[:, r0 - (row0 - halo):r1 - (row0 - halo), c0 - (col0 - halo):c1 - (col0 - halo)] = ds.read(
        window=Window(c0, r0, c1 - c0, r1 - r0))
    return out


def blocks(shape: tuple[int, int], size: int = BLOCK) -> Iterator[tuple[int, int, int, int]]:
    """(row0, col0, h, w) of each block of a raster."""
    for r in range(0, shape[0], size):
        for c in range(0, shape[1], size):
            yield r, c, min(size, shape[0] - r), min(size, shape[1] - c)


def features_at(path, rows: np.ndarray, cols: np.ndarray, month: int) -> tuple[list[str], np.ndarray]:
    """Single features of the composite at the given pixels (any order); only blocks holding a sample are computed."""
    names: list[str] = []
    out = None
    with rasterio.open(path) as ds:
        for r0, c0, h, w in blocks(ds.shape):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + h) & (cols >= c0) & (cols < c0 + w))
            if not len(sel):
                continue
            names, f = single_features(read_padded(ds, r0, c0, h, w), month)
            if out is None:
                out = np.full((len(rows), len(names)), np.nan, np.float32)
            out[sel] = f[rows[sel] - r0 + HALO, cols[sel] - c0 + HALO]
    if out is None:
        names = feature_names("single")
        out = np.zeros((0, len(names)), np.float32)
    return names, out


def read_lags(lag_dss: dict, row0: int, col0: int, h: int, w: int) -> dict[int, np.ndarray | None]:
    """Per-lag point features of the block (None where the lag composite is missing)."""
    out: dict[int, np.ndarray | None] = {}
    for k in LAGS:
        ds = lag_dss.get(k)
        out[k] = None if ds is None else lag_point_features(ds.read(window=Window(col0, row0, w, h)))
    return out


def seasonal_features_at(path, lag_paths: dict, rows: np.ndarray, cols: np.ndarray,
                         month: int) -> tuple[list[str], np.ndarray]:
    """Seasonal features (single columns first) at the given pixels. ``lag_paths`` maps each lag to a local
    composite path or None (missing: its features are NaN)."""
    names = seasonal_names(feature_names("single"))
    out = np.full((len(rows), len(names)), np.nan, np.float32)
    with ExitStack() as stack:
        ds = stack.enter_context(rasterio.open(path))
        lag_dss = {k: (None if p is None else stack.enter_context(rasterio.open(p))) for k, p in lag_paths.items()}
        for r0, c0, h, w in blocks(ds.shape):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + h) & (cols >= c0) & (cols < c0 + w))
            if not len(sel):
                continue
            _, f = single_features(read_padded(ds, r0, c0, h, w), month)
            f = seasonal_features(f[HALO:HALO + h, HALO:HALO + w], read_lags(lag_dss, r0, c0, h, w))
            out[sel] = f[rows[sel] - r0, cols[sel] - c0]
    return names, out


def read_series(dss: list, row0: int, col0: int, h: int, w: int) -> np.ndarray:
    """``(T, h, w, 4)`` NDVI / NDBI / MNDWI / valid flag of each month's composite (None = missing composite, all NaN)."""
    return np.stack([series_features(None if ds is None else ds.read(window=Window(col0, row0, w, h)), (h, w))
                     for ds in dss])


def yearly_features_at(path, stack_paths: list, stack_months: list[int], rows: np.ndarray, cols: np.ndarray,
                       month: int) -> tuple[list[str], np.ndarray]:
    """Yearly features (single columns first) at the given pixels. ``stack_paths`` are the local composite paths
    of the 12-month stack, oldest first, anchor last (None = missing)."""
    names = yearly_names(feature_names("single"))
    out = np.full((len(rows), len(names)), np.nan, np.float32)
    with ExitStack() as stack:
        ds = stack.enter_context(rasterio.open(path))
        dss = [None if p is None else stack.enter_context(rasterio.open(p)) for p in stack_paths]
        for r0, c0, h, w in blocks(ds.shape):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + h) & (cols >= c0) & (cols < c0 + w))
            if not len(sel):
                continue
            _, f = single_features(read_padded(ds, r0, c0, h, w), month)
            f = yearly_features(f[HALO:HALO + h, HALO:HALO + w], read_series(dss, r0, c0, h, w), stack_months)
            out[sel] = f[rows[sel] - r0, cols[sel] - c0]
    return names, out
