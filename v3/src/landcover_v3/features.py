"""Features of one monthly composite (the *single* mode). Pure, no I/O.

Input: a composite ``(7, *sp)`` int16 with bands B02, B03, B04, B08, B11, src_day, quality. The anchor pixel is
valid when quality < 2. Output: float32 ``(*sp, F)`` and the ordered names. Groups:

* anchor bands and the indices NDVI, NDWI, MNDWI, NDBI (NaN where the anchor is invalid)
* spatial context: focal mean/std of NDVI, NDBI and B11 over 5x5, 11x11 and 31x31 windows, plus the deviation
  from the 11x11 mean
* month encoding: sin/cos of the calendar month
* fine texture / edge: 3x3 standard deviation and the gradient magnitude of B04, B08, B11 and NDVI
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

BANDS = ("B02", "B03", "B04", "B08", "B11")
INDICES = ("ndvi", "ndwi", "mndwi", "ndbi")
QUALITY_NODATA = 2
SPATIAL_RADII = (2, 5, 15)
SPATIAL_DEV_RADIUS = 5
HALO = max(SPATIAL_RADII)           # pixels of context a window needs around it
TEXTURE_SERIES = ("B04", "B08", "B11", "ndvi")


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a - b) / (a + b)
    out[~np.isfinite(out)] = np.nan
    return out


def _focal(x: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware box mean and std over (2r+1)^2 pixels; the border counts as missing."""
    size = 2 * r + 1
    ok = np.isfinite(x)
    x0 = np.where(ok, x, 0).astype(np.float64)
    n = ndimage.uniform_filter(ok.astype(np.float64), size, mode="constant")
    m1 = ndimage.uniform_filter(x0, size, mode="constant")
    m2 = ndimage.uniform_filter(x0 * x0, size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = m1 / n
        std = np.sqrt(np.maximum(m2 / n - mean * mean, 0))
    miss = n < 1e-3
    return np.where(miss, np.nan, mean).astype(np.float32), np.where(miss, np.nan, std).astype(np.float32)


def _edge(x: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude; NaN where the pixel or a neighbour is missing."""
    ok = ndimage.minimum_filter(np.isfinite(x).astype(np.uint8), 3, mode="constant") > 0
    x0 = np.where(np.isfinite(x), x, 0).astype(np.float64)
    g = np.hypot(ndimage.sobel(x0, 0), ndimage.sobel(x0, 1))
    return np.where(ok, g, np.nan).astype(np.float32)


def single_features(comp: np.ndarray, month: int) -> tuple[list[str], np.ndarray]:
    """``(7, *sp)`` composite of calendar ``month`` -> (names, ``(*sp, F)`` float32)."""
    if comp.ndim != 3 or comp.shape[0] != 7:
        raise ValueError(f"expected a (7, h, w) composite, got {comp.shape}")
    valid = comp[6] < QUALITY_NODATA
    bands = comp[:5].astype(np.float32)
    bands[:, ~valid] = np.nan
    g, r, nir, swir = bands[1], bands[2], bands[3], bands[4]
    series = {**dict(zip(BANDS, bands)), "ndvi": _norm_diff(nir, r), "ndwi": _norm_diff(g, nir),
              "mndwi": _norm_diff(g, swir), "ndbi": _norm_diff(swir, nir)}
    feats: dict[str, np.ndarray] = dict(series)
    for name in ("ndvi", "ndbi", "B11"):
        for rad in SPATIAL_RADII:
            mean, std = _focal(series[name], rad)
            feats[f"sp_{name}_mean{2 * rad + 1}"] = mean
            feats[f"sp_{name}_std{2 * rad + 1}"] = std
            if rad == SPATIAL_DEV_RADIUS:
                feats[f"sp_{name}_dev{2 * rad + 1}"] = (series[name] - mean).astype(np.float32)
    shape = valid.shape
    angle = 2 * np.pi * (month - 1) / 12
    feats["month_sin"] = np.full(shape, np.sin(angle), np.float32)
    feats["month_cos"] = np.full(shape, np.cos(angle), np.float32)
    for name in TEXTURE_SERIES:
        feats[f"tex_{name}_std3"] = _focal(series[name], 1)[1]
        feats[f"edge_{name}"] = _edge(series[name])
    names = list(feats)
    return names, np.stack([feats[n] for n in names], axis=-1).astype(np.float32)


MODES = ("single",)


def feature_names(mode: str) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; known: {list(MODES)}")
    return single_features(np.zeros((7, 1, 1), np.int16), 1)[0]
