"""Label pipeline — 7-class LandCoverNet labels to the 4 target classes.

This is the categorical code path. It stays deliberately separate from the
continuous band resampling in ``lcn.composite``: class ids are never averaged.
Two steps, in this order (the order matters — see the plan's label contract):

  1. **Remap 7 -> 4 BEFORE coarsening**, via an explicit lookup table, so the
     majority vote is computed in the target taxonomy, not the source one.
  2. **Coarsen 10m -> 50m by majority vote (mode)** over each 5x5 block of 10m
     pixels, retaining per-50m-cell **purity** (the fraction of that cell's
     valid children that agree with the winning class).

Source taxonomy (LandCoverNet Africa v1.0). The numeric values below are the
ground truth confirmed two ways: the official dataset documentation legend
table AND the palette colormap embedded in the label GeoTIFFs themselves.

    value  color     class
    -----  --------  --------------------------
      0    -         No Data
      1    #0000ff   Water
      2    #888888   Artificial Bareground
      3    #d1a46d   Natural Bareground
      4    #f5f5ff   Permanent Snow/Ice
      5    #d64c2b   Woody Vegetation
      6    #186818   Cultivated Vegetation
      7    #00ff00   (Semi) Natural Vegetation

CAUTION: the numeric order is NOT the taxonomy-tree order. Cultivated
Vegetation is **6**, not 5 — assuming 5 would silently map Woody Vegetation to
Agricultural. The lookup table below is keyed on these verified values.

Target taxonomy (the 4 classes we actually model):
    0 Water        <- source 1 (Water)
    1 Human Made   <- source 2 (Artificial Bareground)
    2 Agricultural <- source 6 (Cultivated Vegetation)
    3 Other        <- source 3,4,5,7 (Natural Bareground, Snow/Ice,
                                      Woody, (Semi) Natural Vegetation)

"Buildings" is intentionally *not* a class: LandCoverNet cannot separate
buildings from other artificial surfaces, so buildings live inside "Human
Made" and never appear as their own target (see the PRD's Out of Scope).
"""

from __future__ import annotations

import numpy as np

# --- source taxonomy ---------------------------------------------------------
SOURCE_NODATA = 0  # LandCoverNet label nodata value

# --- target taxonomy ---------------------------------------------------------
WATER = 0
HUMAN_MADE = 1
AGRICULTURAL = 2
OTHER = 3
TARGET_NAMES = ["Water", "Human Made", "Agricultural", "Other"]
N_TARGET_CLASSES = len(TARGET_NAMES)  # 4

# Coarsened cells with no valid child (all-nodata) are written as this sentinel
# so they are distinct from the real "Other" class and get dropped downstream.
TARGET_NODATA = np.uint8(255)

# --- explicit 7 -> 4 lookup table --------------------------------------------
# Indexed by source class value (0..7). Sized 256 so any stray value indexes
# safely to nodata. This is the ONE place the remap is defined.
REMAP_LUT = np.full(256, TARGET_NODATA, dtype=np.uint8)
REMAP_LUT[1] = WATER          # Water
REMAP_LUT[2] = HUMAN_MADE     # Artificial Bareground
REMAP_LUT[3] = OTHER          # Natural Bareground
REMAP_LUT[4] = OTHER          # Permanent Snow/Ice
REMAP_LUT[5] = OTHER          # Woody Vegetation
REMAP_LUT[6] = AGRICULTURAL   # Cultivated Vegetation
REMAP_LUT[7] = OTHER          # (Semi) Natural Vegetation
# REMAP_LUT[0] stays TARGET_NODATA (source No Data).

# 50m target over a 10m native label grid -> 5x5 blocks (mirrors the composite).
DEFAULT_FACTOR = 5


def remap_labels(src: np.ndarray) -> np.ndarray:
    """Remap a 7-class source label raster to the 4 target classes.

    Applied *before* coarsening. Source nodata (0) and any out-of-range value
    become ``TARGET_NODATA`` (255). Returns a uint8 array the same shape as
    ``src`` holding target ids 0..3 (or 255).
    """
    return REMAP_LUT[np.asarray(src).astype(np.intp) & 0xFF]


def coarsen_labels(remapped: np.ndarray, factor: int = DEFAULT_FACTOR):
    """Coarsen a remapped label raster to 50m by **majority vote (mode)**.

    Categorical code path — never averages class ids. Over each non-overlapping
    ``factor``x``factor`` block, the winning class is the one with the most
    valid (non-nodata) children; ties break to the lowest class id
    (deterministic). Trailing rows/cols that don't fill a whole block are
    cropped — the exact same crop ``lcn.composite.block_mean`` uses — so the
    coarsened label grid stays pixel-aligned with the 50m feature grid.

    Parameters
    ----------
    remapped : (H, W) uint8
        Target-class labels (0..3) with 255 for nodata, as from ``remap_labels``.
    factor : int
        Block size (5 for 10m -> 50m).

    Returns
    -------
    labels : (H//factor, W//factor) uint8
        Per-cell majority class (0..3); ``TARGET_NODATA`` where a cell has no
        valid child.
    purity : (H//factor, W//factor) float32
        Fraction of each cell's *valid* children agreeing with the majority
        class, in [0, 1]; 0.0 where the cell is all nodata.
    """
    arr = np.asarray(remapped)
    h, w = arr.shape
    hb, wb = h // factor, w // factor
    cropped = arr[: hb * factor, : wb * factor]
    blocks = cropped.reshape(hb, factor, wb, factor)

    # Count each target class per block. With only 4 classes this is a cheap,
    # fully-vectorized alternative to a generic per-block mode.
    counts = np.stack(
        [(blocks == c).sum(axis=(1, 3)) for c in range(N_TARGET_CLASSES)],
        axis=0,
    ).astype(np.int32)  # (4, hb, wb)

    valid = counts.sum(axis=0)  # valid children per cell (0..factor**2)
    majority = counts.argmax(axis=0).astype(np.uint8)  # ties -> lowest id
    top = counts.max(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        purity = np.where(valid > 0, top / valid, 0.0).astype(np.float32)

    labels = majority
    labels[valid == 0] = TARGET_NODATA
    return labels, purity


def read_label_raster(path: str) -> np.ndarray:
    """Read band 1 of a LandCoverNet label GeoTIFF as a 2-D array."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1)
