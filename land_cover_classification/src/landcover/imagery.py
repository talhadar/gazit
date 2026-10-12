"""Image I/O and normalization: the only module that knows about file formats.

Everything is converted to a `Scene`: 4 reflectance bands (B02, B03, B04, B08) as
float32 plus a boolean validity mask. Invalid pixels hold NaN reflectance.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

SPECTRAL_BANDS = ("B02", "B03", "B04", "B08")
SCL_BAND = "SCL"

# From processing baseline 04.00 (Jan 2022) L2A DNs carry a +1000 offset.
OFFSET_FROM_BASELINE = 4.0
BOA_ADD_OFFSET = 1000
QUANTIFICATION = 10000.0

_BASELINE_IN_NAME = re.compile(r"_N(\d{2})(\d{2})(?:_|$)")


@dataclass
class Scene:
    reflectance: np.ndarray  # (4, H, W) float32, NaN where invalid
    valid: np.ndarray  # (H, W) bool

    @property
    def shape(self) -> tuple[int, int]:
        return self.valid.shape


def parse_baseline_from_name(name: str) -> float:
    """Processing baseline from a Sentinel-2 product name, e.g. '..._N0512_...' -> 5.12."""
    match = _BASELINE_IN_NAME.search(Path(name).stem)
    if match is None:
        raise ValueError(
            f"No processing baseline (N0xxx) found in file name {Path(name).name!r}"
        )
    return int(match.group(1)) + int(match.group(2)) / 100


def baseline_from_item_properties(properties: dict) -> float:
    """Processing baseline from STAC item properties, e.g. 's2:processing_baseline': '02.12'."""
    return float(properties["s2:processing_baseline"])


def needs_offset(baseline: float) -> bool:
    return baseline >= OFFSET_FROM_BASELINE


def normalize(
    dn: np.ndarray, scl: np.ndarray, apply_offset: bool, invalid_scl: tuple[int, ...]
) -> Scene:
    """Turn raw uint16 DNs (4, H, W) and an SCL layer (H, W) into a Scene."""
    if dn.shape[0] != len(SPECTRAL_BANDS):
        raise ValueError(f"Expected {len(SPECTRAL_BANDS)} spectral bands, got {dn.shape[0]}")
    valid = ~np.isin(scl, invalid_scl) & np.any(dn != 0, axis=0)

    reflectance = dn.astype(np.float32)
    if apply_offset:
        reflectance -= BOA_ADD_OFFSET
    reflectance /= QUANTIFICATION
    reflectance[:, ~valid] = np.nan
    return Scene(reflectance=reflectance, valid=valid)


def read_user_tif(
    path: str | Path,
    band_layout: tuple[str, ...],
    invalid_scl: tuple[int, ...],
    window: Window | None = None,
) -> Scene:
    """Read (a window of) one of the user's multi-band GeoTIFFs into a Scene.

    The baseline offset is decided from the N0xxx part of the file name.
    """
    apply_offset = needs_offset(parse_baseline_from_name(str(path)))
    spectral_idx = [band_layout.index(b) + 1 for b in SPECTRAL_BANDS]
    scl_idx = band_layout.index(SCL_BAND) + 1
    with rasterio.open(path) as src:
        dn = src.read(spectral_idx, window=window)
        scl = src.read(scl_idx, window=window)
    return normalize(dn, scl, apply_offset, invalid_scl)
