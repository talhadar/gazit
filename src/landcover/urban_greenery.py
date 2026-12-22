"""Urban greenery as landscape: an opt-in cleanup of yearly v1 class maps.

The v1 ``agricultural`` class also catches irrigated parks, lawns and street greenery. This rule relabels
agriculture that sits inside the built-up area of the same map as ``other`` unless it was cultivated that year:

1. City envelope: ``human_made`` pixels joined across gaps up to ``2 * GAP_RADIUS_M`` (a morphological
   closing with a disk of radius ``GAP_RADIUS_M``), with enclosed holes filled.
2. A connected (8-neighbour) agricultural patch is relabelled only when all of it lies inside the envelope and
   it does not touch the edge of the analysed grid, where its full extent is unknown.
3. Cultivation safeguard: a patch is kept when at least ``EVENT_SHARE`` of its pixels show a cultivation event
   in the 12-month window: NDVI <= ``EVENT_NDVI_LOW`` in some valid month and >= ``EVENT_NDVI_HIGH`` in another.
4. Field safeguard: connected crop often merges many fields, orchards and lawns into one patch, so within a
   patch that would be relabelled a pixel stays crop when at least ``EVENT_SHARE`` of the crop pixels in the
   ``LOCAL_WINDOW_M`` square around it show a cultivation event. Kept groups smaller than ``MIN_KEPT_HA`` are
   relabelled anyway, so park speckle does not survive.

It uses only the class map and imagery being processed, so the result follows land-use change year to year.
Orchards and other farms inside the envelope count as urban greenery by design.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

RULE_VERSION = 2
VARIANT = f"urban-greenery-v{RULE_VERSION}"   # class map store variant: cleaned entries never mix with plain ones
CLASS_SUFFIX = "_urban_class.tif"
GAP_RADIUS_M = 150.0
EVENT_NDVI_LOW = 0.20
EVENT_NDVI_HIGH = 0.45
EVENT_SHARE = 0.5
LOCAL_WINDOW_M = 50.0
MIN_KEPT_HA = 0.1
CONTEXT_PX = 100          # imagery and classes around the polygon the rule sees: 1 km on the 10 m grid
RED_BAND, NIR_BAND, QUALITY_BAND = 3, 4, 7   # 1-based bands of a 7-band composite or mosaic
QUALITY_VALID_BELOW = 2
NEIGHBOURS = ndimage.generate_binary_structure(2, 2)


@dataclass(frozen=True)
class Codes:
    agricultural: int
    human_made: int
    other: int


def codes_from_names(names: dict) -> Codes:
    """Class codes from a ``{code: name}`` mapping (keys may be strings, as in a class map manifest)."""
    by_name = {str(v): int(k) for k, v in names.items()}
    missing = [n for n in ("agricultural", "human_made", "other") if n not in by_name]
    if missing:
        raise ValueError(f"urban greenery needs the classes {missing}, which the model does not have")
    return Codes(by_name["agricultural"], by_name["human_made"], by_name["other"])


def settings() -> dict:
    """The rule's fixed settings, recorded next to every cleaned map."""
    return {"version": RULE_VERSION, "gap_radius_m": GAP_RADIUS_M, "closes_gaps_up_to_m": 2 * GAP_RADIUS_M,
            "event_ndvi_low": EVENT_NDVI_LOW, "event_ndvi_high": EVENT_NDVI_HIGH, "event_share": EVENT_SHARE,
            "local_window_m": LOCAL_WINDOW_M, "min_kept_ha": MIN_KEPT_HA, "context_px": CONTEXT_PX}


def city_envelope(built: np.ndarray, radius_px: float) -> np.ndarray:
    """``built`` closed with a disk of ``radius_px`` and hole-filled. Beyond the grid counts as not built."""
    pad = int(np.ceil(radius_px)) + 1
    b = np.pad(built.astype(bool), pad)
    grown = ndimage.distance_transform_edt(~b) <= radius_px
    closed = (ndimage.distance_transform_edt(grown) > radius_px) | b
    return ndimage.binary_fill_holes(closed)[pad:-pad, pad:-pad]


def ndvi_range(images: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel minimum and maximum NDVI over the valid months of aligned 7-band images (NaN: no valid month)."""
    lo = hi = None
    for path in images:
        with rasterio.open(path) as src:
            red, nir = (src.read(b).astype(np.float32) for b in (RED_BAND, NIR_BAND))
            valid = src.read(QUALITY_BAND) < QUALITY_VALID_BELOW
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (nir - red) / (nir + red)
        ndvi[~valid | ~np.isfinite(ndvi)] = np.nan
        if lo is None:
            lo, hi = ndvi.copy(), ndvi.copy()
        else:
            lo, hi = np.fmin(lo, ndvi), np.fmax(hi, ndvi)
    if lo is None:
        raise ValueError("no images")
    return lo, hi


def cultivation_events(ndvi_min: np.ndarray, ndvi_max: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (ndvi_min <= EVENT_NDVI_LOW) & (ndvi_max >= EVENT_NDVI_HIGH)


def urban_greenery(classes: np.ndarray, events: np.ndarray, codes: Codes, pixel_m: float) -> np.ndarray:
    """Boolean mask of the agricultural pixels the rule relabels."""
    crop = classes == codes.agricultural
    envelope = city_envelope(classes == codes.human_made, GAP_RADIUS_M / pixel_m)
    labels, n = ndimage.label(crop, structure=NEIGHBOURS)
    flat = labels.ravel()
    size = np.bincount(flat, minlength=n + 1)
    inside = np.bincount(flat, weights=envelope.ravel(), minlength=n + 1)
    cultivated = np.bincount(flat, weights=(events & crop).ravel(), minlength=n + 1)
    relabel = (size > 0) & (inside == size) & (cultivated < EVENT_SHARE * size)
    relabel[0] = False
    relabel[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = False
    candidates = relabel[labels]
    fields = candidates & locally_cultivated(crop, events, pixel_m)
    groups, m = ndimage.label(fields, structure=NEIGHBOURS)
    big = np.bincount(groups.ravel(), minlength=m + 1) >= MIN_KEPT_HA * 1e4 / pixel_m ** 2
    big[0] = False
    return candidates & ~big[groups]


def locally_cultivated(crop: np.ndarray, events: np.ndarray, pixel_m: float) -> np.ndarray:
    """Crop pixels where at least ``EVENT_SHARE`` of the crop pixels in the surrounding square show an event."""
    size = max(1, int(round(LOCAL_WINDOW_M / pixel_m))) | 1
    def count(a: np.ndarray) -> np.ndarray:
        return np.rint(ndimage.uniform_filter(a.astype(np.float32), size, mode="constant") * size * size)
    return crop & (count(events & crop) >= EVENT_SHARE * count(crop))


def clean(classes: np.ndarray, images: list[Path], codes: Codes, pixel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(cleaned classes, relabelled mask) for a class map and its 12 aligned monthly images."""
    events = cultivation_events(*ndvi_range(images))
    if events.shape != classes.shape:
        raise ValueError(f"images {events.shape} and class map {classes.shape} are not on the same grid")
    mask = urban_greenery(classes, events, codes, pixel_m)
    return np.where(mask, codes.other, classes).astype(classes.dtype), mask
