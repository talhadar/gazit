"""Raster reading helpers shared by sampling and prediction."""
from __future__ import annotations

import numpy as np
from rasterio.windows import Window

from landcover.features import QUALITY_NODATA


def read_padded(ds, r0: int, c0: int, h: int, w: int) -> np.ndarray:
    """(7, h, w) int16 window of a composite; area beyond the raster is nodata (quality = 2)."""
    H, W = ds.height, ds.width
    out = np.zeros((7, h, w), np.int16)
    out[6] = QUALITY_NODATA
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + h, H), min(c0 + w, W)
    if rr1 > rr0 and cc1 > cc0:
        out[:, rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = ds.read(
            window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
    return out
