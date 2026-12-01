"""Seasonal stage-1 model: the anchor month M plus lag composites M-k (default k = 3, 6, 9).

Feature order: the anchor's single-image groups (``single_bands`` / ``single_spatial`` / ``single_month``), then
  seasonal_lags      per lag, in ``lag_offsets`` order, the 9 point features (5 bands + 4 indices); no texture
  seasonal_temporal  ``temporal_features`` over the anchor + lags, then two NDVI deltas (anchor minus the max /
                     min lag NDVI), which show a sudden loss of vegetation

Both paths give the same numbers for a pixel: ``compute_window`` (prediction, full windows) and
``compute_patches`` (sampling, patches around pixels). The lag part only needs each pixel's own values, so both
reduce to ``_extra`` on "point images" of shape (7, *spatial).

Training month sets: each tile owns one of {1,4,7,10}, {2,5,8,11}, {3,6,9,12} (seeded, balanced, regions mixed);
lags wrap cyclically inside that set of 4 composites.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

from landcover.features import BANDS, INDICES

from .features import (GROUPS as SINGLE_GROUPS, compute_patches as _single_patches, compute_window as _single_window,
                       single_image_names, temporal_features, _prepare, TEMPORAL_NAMES)

SEASONAL_GROUPS = ("seasonal_lags", "seasonal_temporal")
POINT_NAMES = [*BANDS, *INDICES]
DELTA_NAMES = ["tmp_ndvi_vs_lag_max", "tmp_ndvi_vs_lag_min"]
PHASE_MONTHS = ((1, 4, 7, 10), (2, 5, 8, 11), (3, 6, 9, 12))
LAG_TOLERANCE = 1   # a lag composite may be one month earlier or later than its nominal month


def split_groups(groups: Sequence[str]) -> tuple[list[str], list[str]]:
    """(anchor single-image groups, seasonal groups)."""
    unknown = [g for g in groups if g not in (*SINGLE_GROUPS, *SEASONAL_GROUPS)]
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}")
    if "single_temporal" in groups:
        raise ValueError("single_temporal needs 12 composites; the seasonal model uses seasonal_temporal")
    return ([g for g in groups if g in SINGLE_GROUPS], [g for g in groups if g in SEASONAL_GROUPS])


def seasonal_feature_names(groups: Sequence[str], offsets: Sequence[int]) -> list[str]:
    anchor, seasonal = split_groups(groups)
    names = single_image_names(anchor)
    if "seasonal_lags" in seasonal:
        names += [f"lag{k}_{n}" for k in offsets for n in POINT_NAMES]
    if "seasonal_temporal" in seasonal:
        names += TEMPORAL_NAMES + DELTA_NAMES
    return names


def _extra(anchor: np.ndarray, lags: Sequence[np.ndarray], seasonal: Sequence[str]) -> np.ndarray:
    """Lag / temporal features from point images (7, *sp) -> (*sp, F)."""
    sp = anchor.shape[1:]
    parts: list[np.ndarray] = []
    lag_base = [_prepare(x) for x in lags]
    if "seasonal_lags" in seasonal:
        for b in lag_base:
            parts += [b[n][..., None] for n in POINT_NAMES]
    if "seasonal_temporal" in seasonal:
        parts.append(temporal_features(np.stack([anchor, *lags]))[1])
        lag_ndvi = np.stack([b["ndvi"] for b in lag_base])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hi, lo = np.nanmax(lag_ndvi, 0), np.nanmin(lag_ndvi, 0)
        a = _prepare(anchor)["ndvi"]
        parts += [(a - hi)[..., None], (a - lo)[..., None]]
    if not parts:
        return np.zeros((*sp, 0), np.float32)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def compute_window(anchor: np.ndarray, lags: Sequence[np.ndarray], month: int, groups: Sequence[str],
                   offsets: Sequence[int]):
    """Anchor (7, h, w) + lags (each (7, h, w), in ``offsets`` order) -> (names, (h, w, F))."""
    if len(lags) != len(offsets):
        raise ValueError(f"{len(offsets)} lag offsets but {len(lags)} lag images")
    a_groups, seasonal = split_groups(groups)
    for x in lags:
        if x.shape != anchor.shape:
            raise ValueError(f"lag shape {x.shape} differs from anchor shape {anchor.shape}")
    _, feats = _single_window(anchor, month, a_groups)
    return seasonal_feature_names(groups, offsets), np.concatenate([feats, _extra(anchor, lags, seasonal)], axis=-1)


def compute_patches(patches: np.ndarray, lag_points: Sequence[np.ndarray], month: int, groups: Sequence[str],
                    offsets: Sequence[int]):
    """Anchor patches (7, k, P, P) + each lag's values at the k centre pixels ((7, k)) -> (names, (k, F))."""
    if len(lag_points) != len(offsets):
        raise ValueError(f"{len(offsets)} lag offsets but {len(lag_points)} lag images")
    a_groups, seasonal = split_groups(groups)
    h = patches.shape[-1] // 2
    _, feats = _single_patches(patches, month, a_groups)
    return (seasonal_feature_names(groups, offsets),
            np.concatenate([feats, _extra(patches[:, :, h, h], lag_points, seasonal)], axis=-1))


# ---- month sets -----------------------------------------------------------------------------------------

def assign_phases(tiles: Sequence[str], seed: int) -> dict[str, int]:
    """Tile -> month-set index 0, 1 or 2 (``PHASE_MONTHS``). Deterministic for the seed, sizes differ by at most
    one (13 tiles: 5/4/4). Tiles are sorted (neighbouring tile codes are neighbouring regions) and dealt
    round-robin, so every set mixes regions; the seed picks which set gets the extra tile(s) and the order."""
    tiles = sorted(set(tiles))
    if len(tiles) < len(PHASE_MONTHS):
        raise ValueError(f"need at least {len(PHASE_MONTHS)} tiles to cover all 12 months, got {len(tiles)}")
    rng = np.random.default_rng(seed)
    sets = rng.permutation(len(PHASE_MONTHS))
    shift = int(rng.integers(len(PHASE_MONTHS)))
    return {t: int(sets[(i + shift) % len(PHASE_MONTHS)]) for i, t in enumerate(tiles)}


def phase_months(phase: int) -> tuple[int, ...]:
    return PHASE_MONTHS[phase]


def lag_month(month: int, offset: int) -> int:
    """Calendar month ``offset`` months before ``month``, wrapping within the year."""
    return (month - offset - 1) % 12 + 1


# ---- prediction-time checks -------------------------------------------------------------------------------

_YM_RE = re.compile(r"_(\d{4})(\d{2})(?:[._]|$)")


def image_ym(path: Path) -> tuple[int, int] | None:
    m = _YM_RE.search(Path(path).stem)
    return (int(m.group(1)), int(m.group(2))) if m and 1 <= int(m.group(2)) <= 12 else None


def check_lag_months(anchor: Path, lags: Sequence[Path], month: int, offsets: Sequence[int],
                     wrap: bool = False) -> list[str]:
    """Validate the lag images against the run's offsets (+-1 month accepted); returns the months used as
    ``YYYYMM`` (or ``MM`` when a file name carries no year). With ``wrap`` the gap is measured on the calendar
    month only, so lags may wrap within one year (as in training and holdout scoring)."""
    if len(lags) != len(offsets):
        raise ValueError(f"the run needs {len(offsets)} lag images (offsets {list(offsets)}), got {len(lags)}")
    a_ym, used = image_ym(anchor), []
    for lag, k in zip(lags, offsets):
        l_ym = image_ym(lag)
        if l_ym is None:
            raise ValueError(f"cannot read the month of lag image {Path(lag).name!r} (expected ..._YYYYMM.tif)")
        if a_ym is not None and not wrap:
            gap = (a_ym[0] * 12 + a_ym[1]) - (l_ym[0] * 12 + l_ym[1])
        else:
            gap = (month - l_ym[1]) % 12
        if abs(gap - k) > LAG_TOLERANCE:
            raise ValueError(f"lag image {Path(lag).name!r} is {gap} months before the anchor; "
                             f"the run expects {k} (+-{LAG_TOLERANCE})")
        used.append(f"{l_ym[0]}{l_ym[1]:02d}" if a_ym is not None else f"{l_ym[1]:02d}")
    return used
