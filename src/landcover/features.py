"""Shared feature function used by both sampling and inference (pure, no I/O).

Input: a stack of monthly composites, shape (12, 7, *spatial) int16, with bands
B02, B03, B04, B08, B11, src_day, quality. A month is valid for a pixel when
quality < 2 (clean or fallback). Output: float32 array (*spatial, F) plus the
ordered feature names. Statistics use valid months only; NaN where none.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy import ndimage

BANDS = ("B02", "B03", "B04", "B08", "B11")
INDICES = ("ndvi", "ndwi", "mndwi", "ndbi")
STATS = ("min", "p10", "p25", "median", "p75", "p90", "max", "std")
_PCT = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}
SEASONS = {"djf": (12, 1, 2), "mam": (3, 4, 5), "jja": (6, 7, 8), "son": (9, 10, 11)}
QUALITY_NODATA = 2


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    halo: int  # spatial halo (pixels) the group needs around a window
    compute: Callable[["_Ctx"], dict[str, np.ndarray]]


@dataclass
class _Ctx:
    bands: np.ndarray  # (12, 5, *sp) float32, NaN where invalid
    indices: np.ndarray  # (12, 4, *sp) float32, NaN where invalid
    valid: np.ndarray  # (12, *sp) bool
    groups: frozenset[str]
    memo: dict = field(default_factory=dict)  # temporal stats shared between groups


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num, den = a - b, a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~np.isfinite(out)] = np.nan
    return out


def compute_indices(bands: np.ndarray) -> np.ndarray:
    """(12, 5, *sp) -> (12, 4, *sp): NDVI, NDWI (G/NIR), MNDWI (G/SWIR), NDBI (SWIR/NIR)."""
    g, r, nir, swir = bands[:, 1], bands[:, 2], bands[:, 3], bands[:, 4]
    return np.stack([_norm_diff(nir, r), _norm_diff(g, nir), _norm_diff(g, swir), _norm_diff(swir, nir)], axis=1)


def _stats(x: np.ndarray) -> dict[str, np.ndarray]:
    """Order-invariant stats along axis 0 of (12, *sp), ignoring NaN."""
    n = np.sum(~np.isnan(x), axis=0)
    srt = np.sort(x, axis=0)  # NaN sorted last
    out: dict[str, np.ndarray] = {}
    none = n == 0
    with np.errstate(invalid="ignore"):
        for name, q in _PCT.items():
            pos = q * (np.maximum(n, 1) - 1)
            lo = np.floor(pos).astype(int)
            hi = np.minimum(lo + 1, np.maximum(n, 1) - 1)
            frac = (pos - lo).astype(np.float32)
            vlo = np.take_along_axis(srt, lo[None], 0)[0]
            vhi = np.take_along_axis(srt, hi[None], 0)[0]
            out[name] = vlo + (vhi - vlo) * frac
        out["min"] = srt[0]
        last = np.take_along_axis(srt, (np.maximum(n, 1) - 1)[None], 0)[0]
        out["max"] = last
        mean = np.nansum(x, axis=0) / np.maximum(n, 1)
        var = np.nansum((x - mean) ** 2, axis=0) / np.maximum(n, 1)
        out["std"] = np.sqrt(var)
    for k in out:
        out[k] = np.where(none, np.nan, out[k]).astype(np.float32)
    return out


def _nanmean0(x: np.ndarray) -> np.ndarray:
    n = np.sum(~np.isnan(x), axis=0)
    s = np.nansum(x, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)


def _cached_stats(c: _Ctx, name: str, x: np.ndarray) -> dict[str, np.ndarray]:
    if name not in c.memo:
        c.memo[name] = _stats(x)
    return c.memo[name]


def _temporal_stats(c: _Ctx) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    series = [(b, c.bands[:, i]) for i, b in enumerate(BANDS)]
    if "monthly_indices" in c.groups:
        series += [(n, c.indices[:, i]) for i, n in enumerate(INDICES)]
    for name, x in series:
        for stat, arr in _cached_stats(c, name, x).items():
            out[f"{name}_{stat}"] = arr
    return out


def _ndvi_seasonality(c: _Ctx) -> dict[str, np.ndarray]:
    ndvi = c.indices[:, 0]
    s = _stats(ndvi)
    out = {"ndvi_amplitude": (s["p90"] - s["p10"]).astype(np.float32)}
    filled = np.where(np.isnan(ndvi), -np.inf, ndvi)
    arg = np.argmax(filled, axis=0).astype(np.float32) + 1
    out["ndvi_max_month"] = np.where(c.valid.any(axis=0) & ~np.isnan(ndvi).all(axis=0), arg, np.nan).astype(np.float32)
    for sname, months in SEASONS.items():
        out[f"ndvi_{sname}"] = _nanmean0(ndvi[[m - 1 for m in months]])
    return out


def _valid_count(c: _Ctx) -> dict[str, np.ndarray]:
    return {"valid_months": c.valid.sum(axis=0).astype(np.float32)}


# Spatial context: neighbourhood statistics of a few temporal summaries. Box windows of
# (2r+1)^2 pixels at 10 m: 5x5 (50 m), 11x11 (110 m), 31x31 (310 m). Built-up areas are
# spatially heterogeneous (high local std of NDBI/NDVI), bare desert is smooth; this is
# what separates human_made from other where spectra alone overlap.
SPATIAL_RADII = (2, 5, 15)
SPATIAL_DEV_RADIUS = 5
SPATIAL_BASES = (("ndvi_median", "ndvi", 0, "median"), ("ndbi_median", "ndbi", 3, "median"),
                 ("B11_median", "B11", 4, "median"), ("ndvi_max", "ndvi", 0, "max"))


def _focal(x: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware box mean and std over (2r+1)^2 pixels; the border counts as missing."""
    size = 2 * r + 1
    ok = np.isfinite(x)
    x0 = np.where(ok, x, 0).astype(np.float64)  # float64: running sums must not depend on position
    n = ndimage.uniform_filter(ok.astype(np.float64), size, mode="constant")
    m1 = ndimage.uniform_filter(x0, size, mode="constant")
    m2 = ndimage.uniform_filter(x0 * x0, size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = m1 / n
        std = np.sqrt(np.maximum(m2 / n - mean * mean, 0))
    miss = n < 1e-3
    return np.where(miss, np.nan, mean).astype(np.float32), np.where(miss, np.nan, std).astype(np.float32)


def _spatial_context(c: _Ctx) -> dict[str, np.ndarray]:
    if c.valid.ndim != 3:
        raise ValueError("spatial_context needs a 2-D window (12, 7, h, w)")
    out: dict[str, np.ndarray] = {}
    for label, series, i, stat in SPATIAL_BASES:
        x = c.indices[:, i] if series in INDICES else c.bands[:, i]
        base = _cached_stats(c, series, x)[stat]
        for r in SPATIAL_RADII:
            mean, std = _focal(base, r)
            out[f"sp_{label}_mean{2 * r + 1}"] = mean
            out[f"sp_{label}_std{2 * r + 1}"] = std
            if r == SPATIAL_DEV_RADIUS:
                out[f"sp_{label}_dev{2 * r + 1}"] = (base - mean).astype(np.float32)
    return out


# Registry. "monthly_indices" has no output of its own: it enables index
# computation, whose per-month values feed the other groups.
GROUPS: dict[str, FeatureGroup] = {
    g.name: g
    for g in (
        FeatureGroup("monthly_indices", 0, lambda c: {}),
        FeatureGroup("temporal_stats", 0, _temporal_stats),
        FeatureGroup("ndvi_seasonality", 0, _ndvi_seasonality),
        FeatureGroup("valid_count", 0, _valid_count),
        FeatureGroup("spatial_context", max(SPATIAL_RADII), _spatial_context),
    )
}


def _resolve(groups: Sequence[str]) -> list[FeatureGroup]:
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}; known: {sorted(GROUPS)}")
    return [GROUPS[g] for g in groups]


def required_halo(groups: Sequence[str]) -> int:
    return max((g.halo for g in _resolve(groups)), default=0)


def compute_features(stack: np.ndarray, groups: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """(12, 7, *sp) composites -> (names, (*sp, F) float32)."""
    if stack.ndim < 3 or stack.shape[0] != 12 or stack.shape[1] != 7:
        raise ValueError(f"expected (12, 7, ...) stack, got {stack.shape}")
    resolved = _resolve(groups)
    valid = stack[:, 6] < QUALITY_NODATA
    bands = stack[:, :5].astype(np.float32)
    bands[~np.broadcast_to(valid[:, None], bands.shape)] = np.nan
    ctx = _Ctx(bands, compute_indices(bands), valid, frozenset(groups))
    feats: dict[str, np.ndarray] = {}
    for g in resolved:
        feats.update(g.compute(ctx))
    names = list(feats)
    sp = stack.shape[2:]
    if not names:
        return names, np.zeros((*sp, 0), np.float32)
    return names, np.stack([feats[n] for n in names], axis=-1).astype(np.float32)


def feature_names(groups: Sequence[str]) -> list[str]:
    """Ordered feature names without needing data."""
    return compute_features(np.zeros((12, 7, 1, 1), np.int16), groups)[0]
