"""Features from ONE monthly composite (7, h, w) int16: B02, B03, B04, B08, B11, src_day, quality.

Groups (config ``features.groups``):
  single_bands   5 bands + NDVI, NDWI, MNDWI, NDBI of the image (9)
  single_spatial neighbourhood mean / std (5x5, 11x11, 31x31) and deviation from the 11x11 mean of
                 NDVI, NDBI, B11, B04 (28). Needs a 15 px halo.
  single_month   the calendar month (1) -- the model knows the season of its input
  single_context multi-scale context for stage 2 (block / street-grid scale): mean / std at 21x21 and 41x41 of
                 NDVI, NDBI, B11 plus deviation from the 41x41 mean; "built-up-like" pixel density at 5x5..41x41;
                 edge density (21x21) and structure-tensor coherence of B08 (roads are linear, roofs are not).
                 Needs a 20 px halo.
  single_temporal per-pixel statistics across the 12 monthly composites (median / std / min / max of NDVI and NDBI,
                 bare-soil and vegetated month fractions, valid-month count). Roofs and pavement are stable over the
                 year, bare soil and fields are not. NOT computed from the single image: ``temporal_features``
                 builds it from all 12 composites; ``compute_window`` / ``compute_patches`` skip it.
  single_fine    fine-scale texture for stage 2 (roof edges, shadows; 11): 3x3 mean / std of B08, B04, NDBI;
                 gradient magnitude of B08 averaged over 3x3 and 5x5; shadow fraction (5x5); B08 / B04 range (3x3).
                 Needs a 3 px halo.

Two implementations of the same numbers: ``compute_window`` (full windows, used by predict) and
``compute_patches`` (a (2*halo+1)^2 patch around each sampled pixel, used by sampling).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

from landcover.features import BANDS, INDICES, QUALITY_NODATA, _focal, compute_indices

GROUPS = ("single_bands", "single_spatial", "single_month", "single_fine", "single_context", "single_temporal")
SPATIAL_RADII = (2, 5, 15)
SPATIAL_DEV_RADIUS = 5
SPATIAL_BASES = ("ndvi", "ndbi", "B11", "B04")
HALO = max(SPATIAL_RADII)
FINE_STAT_BASES = ("B08", "B04", "ndbi")
FINE_GRAD_BASE = "B08"
FINE_GRAD_RADII = (1, 2)       # gradient magnitude averaged over 3x3 and 5x5 (uses pixels out to radius 3)
FINE_SHADOW_RADIUS = 2
SHADOW_B08_MAX = 1000          # a pixel is shadow-like when B08 < this (uncalibrated starting point)
FINE_RANGE_BASES = ("B08", "B04")
FINE_HALO = max(FINE_GRAD_RADII) + 1
CONTEXT_RADII = (10, 20)       # 21x21 and 41x41
CONTEXT_BASES = ("ndvi", "ndbi", "B11")
CONTEXT_DENSITY_RADII = (2, 5, 10, 20)
CONTEXT_EDGE_RADIUS = 10
CONTEXT_COHERENCE_RADIUS = 2
BUILTUP_LIKE_NDBI_MIN = 0.0    # "built-up-like": NDBI > this and NDVI < the next (uncalibrated)
BUILTUP_LIKE_NDVI_MAX = 0.25
CONTEXT_HALO = max(CONTEXT_RADII)
TEMPORAL_BASES = ("ndvi", "ndbi")
TEMPORAL_STATS = ("median", "std", "min", "max")
TEMPORAL_EXTRA = ("bare_frac", "veg_frac", "n_valid")
TEMPORAL_VEG_NDVI = 0.3
TEMPORAL_BARE = (0.10, 0.10)   # NDVI <= and NDBI <= (same as the stage-2 bare-soil filter defaults)
TEMPORAL_NAMES = [f"tmp_{b}_{s}" for b in TEMPORAL_BASES for s in TEMPORAL_STATS] + [f"tmp_{e}" for e in TEMPORAL_EXTRA]


def _check(groups: Sequence[str]) -> None:
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown v2 feature groups: {unknown}; known: {list(GROUPS)}")


def required_halo(groups: Sequence[str]) -> int:
    _check(groups)
    return max(HALO if "single_spatial" in groups else 0, FINE_HALO if "single_fine" in groups else 0,
               CONTEXT_HALO if "single_context" in groups else 0)


def _prepare(img: np.ndarray) -> dict[str, np.ndarray]:
    """(7, *sp) -> per-name float32 arrays (*sp), NaN where the pixel is not valid."""
    valid = img[6] < QUALITY_NODATA
    bands = img[:5].astype(np.float32)
    bands[~np.broadcast_to(valid[None], bands.shape)] = np.nan
    idx = compute_indices(bands[None])[0]
    base = {b: bands[i] for i, b in enumerate(BANDS)}
    base.update({n: idx[i] for i, n in enumerate(INDICES)})
    return base


def _patch_stat(x: np.ndarray, h: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware mean / std of the central (2r+1)^2 pixels of each (P, P) patch; x is (k, P, P)."""
    sub = x[:, h - r:h + r + 1, h - r:h + r + 1].astype(np.float64)
    ok = np.isfinite(sub)
    n = ok.sum((1, 2))
    z = np.where(ok, sub, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = z.sum((1, 2)) / n
        var = (z * z).sum((1, 2)) / n - mean * mean
    std = np.sqrt(np.maximum(var, 0))
    miss = n == 0
    return np.where(miss, np.nan, mean).astype(np.float32), np.where(miss, np.nan, std).astype(np.float32)


def _grad_mag(x: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude over the last two axes; NaN on the border and wherever one of
    the four neighbours is NaN."""
    g = np.full(x.shape, np.nan, np.float32)
    gy = x[..., 2:, 1:-1] - x[..., :-2, 1:-1]
    gx = x[..., 1:-1, 2:] - x[..., 1:-1, :-2]
    g[..., 1:-1, 1:-1] = np.hypot(gx, gy) / 2
    return g


def _window_range(x: np.ndarray, r: int) -> np.ndarray:
    """NaN-aware max - min over (2r+1)^2 pixels; the border counts as missing."""
    size = 2 * r + 1
    ok = np.isfinite(x)
    hi = ndimage.maximum_filter(np.where(ok, x, -np.inf), size, mode="constant", cval=-np.inf)
    lo = ndimage.minimum_filter(np.where(ok, x, np.inf), size, mode="constant", cval=np.inf)
    with np.errstate(invalid="ignore"):
        out = hi - lo
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def _patch_range(x: np.ndarray, h: int, r: int) -> np.ndarray:
    sub = x[:, h - r:h + r + 1, h - r:h + r + 1]
    ok = np.isfinite(sub)
    hi = np.where(ok, sub, -np.inf).max((1, 2))
    lo = np.where(ok, sub, np.inf).min((1, 2))
    with np.errstate(invalid="ignore"):
        out = hi - lo
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def _fine(base: dict[str, np.ndarray], h: int | None) -> dict[str, np.ndarray]:
    """Fine-scale features; ``h`` is the patch centre for patch mode, None for full windows."""
    stat = (lambda x, r: _patch_stat(x, h, r)) if h is not None else _focal  # noqa: E731
    out: dict[str, np.ndarray] = {}
    for b in FINE_STAT_BASES:
        out[f"fine_{b}_mean3"], out[f"fine_{b}_std3"] = stat(base[b], 1)
    g = _grad_mag(base[FINE_GRAD_BASE])
    for r in FINE_GRAD_RADII:
        out[f"fine_grad_mean{2 * r + 1}"] = stat(g, r)[0]
    b8 = base["B08"]
    shadow = np.where(np.isfinite(b8), (b8 < SHADOW_B08_MAX).astype(np.float32), np.nan)
    out[f"fine_shadow{2 * FINE_SHADOW_RADIUS + 1}"] = stat(shadow, FINE_SHADOW_RADIUS)[0]
    for b in FINE_RANGE_BASES:
        out[f"fine_range3_{b}"] = _patch_range(base[b], h, 1) if h is not None else _window_range(base[b], 1)
    return out


def _grad_xy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference (gx, gy) over the last two axes; NaN on the border / next to NaN."""
    gx = np.full(x.shape, np.nan, np.float32)
    gy = np.full(x.shape, np.nan, np.float32)
    gy[..., 1:-1, 1:-1] = (x[..., 2:, 1:-1] - x[..., :-2, 1:-1]) / 2
    gx[..., 1:-1, 1:-1] = (x[..., 1:-1, 2:] - x[..., 1:-1, :-2]) / 2
    return gx, gy


def _context(base: dict[str, np.ndarray], h: int | None, pick) -> dict[str, np.ndarray]:
    """Multi-scale context features; ``h`` is the patch centre for patch mode, None for full windows."""
    stat = (lambda x, r: _patch_stat(x, h, r)) if h is not None else _focal  # noqa: E731
    out: dict[str, np.ndarray] = {}
    for b in CONTEXT_BASES:
        for r in CONTEXT_RADII:
            mean, std = stat(base[b], r)
            out[f"ctx_{b}_mean{2 * r + 1}"], out[f"ctx_{b}_std{2 * r + 1}"] = mean, std
            if r == max(CONTEXT_RADII):
                out[f"ctx_{b}_dev{2 * r + 1}"] = (pick(base[b]) - mean).astype(np.float32)
    ndbi, ndvi = base["ndbi"], base["ndvi"]
    like = np.where(np.isfinite(ndbi) & np.isfinite(ndvi),
                    ((ndbi > BUILTUP_LIKE_NDBI_MIN) & (ndvi < BUILTUP_LIKE_NDVI_MAX)).astype(np.float32), np.nan)
    for r in CONTEXT_DENSITY_RADII:
        out[f"ctx_builtup_like{2 * r + 1}"] = stat(like, r)[0]
    gx, gy = _grad_xy(base["B08"])
    out[f"ctx_edge{2 * CONTEXT_EDGE_RADIUS + 1}"] = stat(np.hypot(gx, gy), CONTEXT_EDGE_RADIUS)[0]
    r = CONTEXT_COHERENCE_RADIUS
    jxx, jyy, jxy = stat(gx * gx, r)[0], stat(gy * gy, r)[0], stat(gx * gy, r)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy)
    out[f"ctx_coherence{2 * r + 1}"] = np.where(np.isfinite(coh), coh, np.nan).astype(np.float32)
    return out


def temporal_features(stack: np.ndarray) -> tuple[list[str], np.ndarray]:
    """(12, 7, ...) int16 monthly composites -> (names, (..., F)) per-pixel temporal statistics.

    Months where a pixel is invalid (quality nodata) are ignored; a pixel with no valid month gets NaN
    (``tmp_n_valid`` = 0)."""
    if stack.ndim < 3 or stack.shape[1] != 7:
        raise ValueError(f"expected (12, 7, ...) stack, got {stack.shape}")
    sp = stack.shape[2:]
    series = {b: np.empty((stack.shape[0], *sp), np.float32) for b in TEMPORAL_BASES}
    for m in range(stack.shape[0]):
        base = _prepare(stack[m])
        for b in TEMPORAL_BASES:
            series[b][m] = base[b]
    ok = np.isfinite(series["ndvi"]) & np.isfinite(series["ndbi"])
    for b in TEMPORAL_BASES:
        series[b][~ok] = np.nan
    n = ok.sum(0)
    feats: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for b in TEMPORAL_BASES:
                x = series[b]
                feats[f"tmp_{b}_median"] = np.nanmedian(x, 0)
                feats[f"tmp_{b}_std"] = np.nanstd(x, 0)
                feats[f"tmp_{b}_min"] = np.nanmin(x, 0)
                feats[f"tmp_{b}_max"] = np.nanmax(x, 0)
        bare = ok & (series["ndvi"] <= TEMPORAL_BARE[0]) & (series["ndbi"] <= TEMPORAL_BARE[1])
        veg = ok & (series["ndvi"] >= TEMPORAL_VEG_NDVI)
        feats["tmp_bare_frac"] = np.where(n > 0, bare.sum(0) / np.maximum(n, 1), np.nan)
        feats["tmp_veg_frac"] = np.where(n > 0, veg.sum(0) / np.maximum(n, 1), np.nan)
    feats["tmp_n_valid"] = n.astype(np.float32)
    return TEMPORAL_NAMES, np.stack([feats[k] for k in TEMPORAL_NAMES], axis=-1).astype(np.float32)


def _compute(img: np.ndarray, month: int, groups: Sequence[str], patches: bool):
    _check(groups)
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1-12, not {month}")
    base = _prepare(img)
    if patches:
        P = img.shape[-1]
        h = P // 2
        pick = lambda x: x[:, h, h]  # noqa: E731
        shape = (img.shape[1],)
    else:
        pick = lambda x: x  # noqa: E731
        shape = img.shape[1:]
    feats: dict[str, np.ndarray] = {}
    for g in groups:
        if g == "single_bands":
            feats.update({n: pick(base[n]).astype(np.float32) for n in (*BANDS, *INDICES)})
        elif g == "single_spatial":
            for b in SPATIAL_BASES:
                for r in SPATIAL_RADII:
                    mean, std = _patch_stat(base[b], h, r) if patches else _focal(base[b], r)
                    feats[f"sp_{b}_mean{2 * r + 1}"] = mean
                    feats[f"sp_{b}_std{2 * r + 1}"] = std
                    if r == SPATIAL_DEV_RADIUS:
                        feats[f"sp_{b}_dev{2 * r + 1}"] = (pick(base[b]) - mean).astype(np.float32)
        elif g == "single_fine":
            feats.update(_fine(base, h if patches else None))
        elif g == "single_context":
            feats.update(_context(base, h if patches else None, pick))
        elif g == "single_temporal":
            continue  # built from all 12 composites by temporal_features, appended after these (see feature_names)
        else:  # single_month
            feats["month"] = np.full(shape, month, np.float32)
    names = list(feats)
    if not names:
        return names, np.zeros((*shape, 0), np.float32)
    return names, np.stack([feats[n] for n in names], axis=-1).astype(np.float32)


def compute_window(img: np.ndarray, month: int, groups: Sequence[str]):
    """(7, h, w) -> (names, (h, w, F)). Pixels within ``halo`` of the window edge see a truncated
    neighbourhood; pad the window by ``required_halo`` and crop."""
    if img.ndim != 3 or img.shape[0] != 7:
        raise ValueError(f"expected (7, h, w) image, got {img.shape}")
    return _compute(img, month, groups, patches=False)


def compute_patches(patches: np.ndarray, month: int, groups: Sequence[str]):
    """(7, k, P, P) patches centred on k pixels (P = 2*halo + 1) -> (names, (k, F))."""
    if patches.ndim != 4 or patches.shape[0] != 7 or patches.shape[2] != patches.shape[3]:
        raise ValueError(f"expected (7, k, P, P) patches, got {patches.shape}")
    if patches.shape[-1] != 2 * required_halo(groups) + 1:
        raise ValueError("patch size does not match the groups' halo")
    return _compute(patches, month, groups, patches=True)


def single_image_names(groups: Sequence[str]) -> list[str]:
    """Names of the features ``compute_window`` / ``compute_patches`` produce (everything but single_temporal)."""
    return _compute(np.zeros((7, 1, 1), np.int16), 1, groups, patches=False)[0]


def feature_names(groups: Sequence[str]) -> list[str]:
    """All feature names in table order: single-image features, then the temporal block if configured."""
    return single_image_names(groups) + (TEMPORAL_NAMES if "single_temporal" in groups else [])
