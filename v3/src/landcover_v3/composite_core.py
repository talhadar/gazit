"""Pure monthly-compositing logic (no I/O).

Inputs are an ordered sequence of acquisitions for one tile-month. SCL is at
20 m; reflectance (B02, B03, B04, B08, B11) is already at 10 m and is loaded
lazily, only for acquisitions that contribute pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

QUALITY_CLEAN, QUALITY_FALLBACK, QUALITY_NODATA = 0, 1, 2
N_BANDS = 5
NODATA_VALUE = 0
WATER_SCL = 6


@dataclass(frozen=True)
class Acquisition:
    day: int  # day of month (1-31)
    scl: np.ndarray  # (h, w) uint8 at 20 m
    load_bands: Callable[[], np.ndarray]  # -> (5, H, W) at 10 m, H = 2h


@dataclass(frozen=True)
class CompositeParams:
    scl_bad: frozenset[int] = frozenset({0, 1, 3, 8, 9, 10})
    dilate_classes: frozenset[int] = frozenset({3, 8, 9})
    dilation_px: int = 2
    fallback_classes: frozenset[int] = frozenset({8, 10})
    nodata_scl: int = 0
    scale: int = 2  # 20 m -> 10 m


@dataclass
class CompositeResult:
    bands: np.ndarray  # (5, H, W) int16
    src_day: np.ndarray  # (H, W) int16, 0 = none
    quality: np.ndarray  # (H, W) uint8
    scenes_used: list[int] = field(default_factory=list)  # indices into input

    def stack(self) -> np.ndarray:
        """7-band int16 array: 5 bands, src_day, quality."""
        return np.concatenate(
            [self.bands, self.src_day[None], self.quality[None].astype(np.int16)]
        )


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation with a (2r+1)^2 square element."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, radius)
    out = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def bad_mask_20m(scl: np.ndarray, p: CompositeParams) -> np.ndarray:
    bad = np.isin(scl, list(p.scl_bad))
    cloud = np.isin(scl, list(p.dilate_classes))
    return bad | dilate(cloud, p.dilation_px)


def _up(a: np.ndarray, scale: int, shape: tuple[int, int]) -> np.ndarray:
    up = np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)
    return up[: shape[0], : shape[1]]


@dataclass(frozen=True)
class FillPlan:
    """Which acquisition fills each pixel, decided from SCL alone (no I/O).

    ``owner`` holds the acquisition index per 10 m pixel (-1 = unfilled) and
    ``kind`` the quality value it is filled with. Per-acquisition selections
    are derived on demand so memory stays at two arrays, not one mask each.
    """

    owner: np.ndarray  # (H, W) int16, -1 = unfilled
    kind: np.ndarray  # (H, W) uint8, QUALITY_*
    needed: tuple[int, ...]  # acquisition indices contributing pixels, sensing order

    def clean_mask(self, i: int) -> np.ndarray:
        return (self.owner == i) & (self.kind == QUALITY_CLEAN)

    def fallback_mask(self, i: int) -> np.ndarray:
        return (self.owner == i) & (self.kind == QUALITY_FALLBACK)


def plan_composite(
    scls: Sequence[np.ndarray],
    params: CompositeParams = CompositeParams(),
    shape_10m: tuple[int, int] | None = None,
) -> FillPlan:
    """Pure planning step. SCLs must be in sensing-time order."""
    if not scls:
        raise ValueError("no acquisitions")
    s = params.scale
    h20, w20 = scls[0].shape
    shape = shape_10m or (h20 * s, w20 * s)
    for scl in scls:
        if scl.shape != (h20, w20):
            raise ValueError("SCL shapes differ")

    owner = np.full(shape, -1, dtype=np.int16)
    kind = np.full(shape, QUALITY_NODATA, dtype=np.uint8)
    unfilled = np.ones(shape, dtype=bool)
    needed: set[int] = set()

    def assign(i: int, sel: np.ndarray, q: int) -> None:
        if not sel.any():
            return
        owner[sel] = i
        kind[sel] = q
        unfilled[sel] = False
        needed.add(i)

    # Pass 1: first clean acquisition per pixel.
    for i, scl in enumerate(scls):
        if not unfilled.any():
            break
        clean = ~_up(bad_mask_20m(scl, params), s, shape)
        assign(i, unfilled & clean, QUALITY_CLEAN)

    # Pass 2: persistence fallback (own SCL, undilated).
    if unfilled.any():
        for classes in (params.fallback_classes, None):
            for i, scl in enumerate(scls):
                if not unfilled.any():
                    break
                up = _up(scl, s, shape)
                if classes is not None:
                    ok = np.isin(up, list(classes))
                else:
                    ok = up != params.nodata_scl
                assign(i, unfilled & ok, QUALITY_FALLBACK)

    return FillPlan(owner, kind, tuple(sorted(needed)))


def apply_plan(
    plan: FillPlan,
    acquisitions: Sequence[Acquisition],
    on_done: Callable[[int], None] | None = None,
) -> CompositeResult:
    """Load each needed acquisition's bands once and write its pixels."""
    shape = plan.owner.shape
    bands = np.full((N_BANDS, *shape), NODATA_VALUE, dtype=np.int16)
    src_day = np.zeros(shape, dtype=np.int16)
    quality = np.full(shape, QUALITY_NODATA, dtype=np.uint8)
    for i in plan.needed:
        sel = plan.owner == i
        data = acquisitions[i].load_bands()
        bands[:, sel] = data[:, sel]
        src_day[sel] = acquisitions[i].day
        quality[sel] = plan.kind[sel]
        del data
        if on_done is not None:
            on_done(i)
    return CompositeResult(bands, src_day, quality, list(plan.needed))


def composite_month(
    acquisitions: Sequence[Acquisition],
    params: CompositeParams = CompositeParams(),
    shape_10m: tuple[int, int] | None = None,
    on_done: Callable[[int], None] | None = None,
) -> CompositeResult:
    """Fill-in composite. Acquisitions must be in sensing-time order."""
    plan = plan_composite([a.scl for a in acquisitions], params, shape_10m)
    return apply_plan(plan, acquisitions, on_done)


@dataclass(frozen=True)
class WaterShare:
    """Per 10 m pixel: share of valid observations that SCL calls water, and the valid count."""

    share: np.ndarray  # (H, W) float32, NaN where there is no valid observation
    valid: np.ndarray  # (H, W) uint8, number of valid observations (saturates at 255)

    def stack(self) -> np.ndarray:
        """2-band float32 array: share, valid-observation count."""
        return np.stack([self.share, self.valid.astype(np.float32)])


def water_share(
    scls: Sequence[np.ndarray],
    params: CompositeParams = CompositeParams(),
    shape_10m: tuple[int, int] | None = None,
) -> WaterShare:
    """SCL water share over the month's scenes (same scenes as the composite).

    An observation is valid where SCL is not masked (the compositor's own bad + dilated-cloud mask), so
    "valid" means the same as a clean composite pixel; water is SCL == 6 among those. Counted at 20 m,
    then upsampled to the composite's 10 m grid.
    """
    if not scls:
        raise ValueError("no acquisitions")
    h20, w20 = scls[0].shape
    s = params.scale
    shape = shape_10m or (h20 * s, w20 * s)
    valid = np.zeros((h20, w20), dtype=np.int32)
    water = np.zeros((h20, w20), dtype=np.int32)
    for scl in scls:
        if scl.shape != (h20, w20):
            raise ValueError("SCL shapes differ")
        ok = ~bad_mask_20m(scl, params)
        valid += ok
        water += ok & (scl == WATER_SCL)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(valid > 0, water / np.maximum(valid, 1), np.nan).astype(np.float32)
    return WaterShare(_up(share, s, shape), _up(np.minimum(valid, 255).astype(np.uint8), s, shape))
