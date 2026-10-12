"""Image I/O and normalization: the only module that knows about file formats.

Everything is converted to a `Scene`: 4 reflectance bands (B02, B03, B04, B08) as
float32 plus a boolean validity mask. Invalid pixels hold NaN reflectance.
"""

import re
import warnings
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

EXPECTED_DTYPE = "uint16"
# Plausible surface reflectance after correction. Slightly negative values occur from
# atmospheric correction noise; a wrongly subtracted offset pushes much of the image below.
REFLECTANCE_RANGE = (-0.05, 1.5)
# Warn when more than this fraction of valid values falls outside REFLECTANCE_RANGE.
OUT_OF_RANGE_WARN_FRACTION = 0.01


class InputError(ValueError):
    """The input file does not match what the classifier expects."""


class NoUsablePixelsError(InputError):
    """Every pixel of the input is masked (cloud, shadow, no-data, ...)."""


class ReflectanceWarning(UserWarning):
    """Corrected reflectance looks implausible, e.g. a wrong baseline offset."""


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
        raise InputError(
            f"No processing baseline (N0xxx) found in file name {Path(name).name!r}; "
            "pass --offset or --no-offset to say whether the +1000 offset applies"
        )
    return int(match.group(1)) + int(match.group(2)) / 100


def baseline_from_item_properties(properties: dict) -> float:
    """Processing baseline from STAC item properties, e.g. 's2:processing_baseline': '02.12'."""
    return float(properties["s2:processing_baseline"])


def needs_offset(baseline: float) -> bool:
    return baseline >= OFFSET_FROM_BASELINE


def resolve_apply_offset(path: str | Path, override: bool | None = None) -> bool:
    """Whether to subtract the +1000 offset: an explicit override wins over the file name."""
    if override is not None:
        return override
    return needs_offset(parse_baseline_from_name(str(path)))


def validate_user_tif(src: rasterio.DatasetReader, band_layout: tuple[str, ...]) -> None:
    """Check band count, dtype and (where present) band descriptions against the layout."""
    name = Path(src.name).name
    if src.count != len(band_layout):
        raise InputError(
            f"{name}: expected {len(band_layout)} bands ({', '.join(band_layout)}), "
            f"found {src.count}"
        )
    wrong = [f"band {i} is {d}" for i, d in enumerate(src.dtypes, start=1) if d != EXPECTED_DTYPE]
    if wrong:
        raise InputError(f"{name}: expected {EXPECTED_DTYPE} bands, but " + ", ".join(wrong))
    described = [(d or "").strip().upper() for d in src.descriptions]
    if any(described):
        for i, (found, expected) in enumerate(zip(described, band_layout), start=1):
            if found and found != expected:
                raise InputError(
                    f"{name}: band {i} is described as {found!r} but the configured layout "
                    f"({', '.join(band_layout)}) expects {expected!r}"
                )


def count_out_of_range(scene: "Scene", crop: tuple[slice, slice] | None = None) -> tuple[int, int]:
    """(values outside REFLECTANCE_RANGE, total values) over valid pixels, optionally cropped."""
    refl = scene.reflectance if crop is None else scene.reflectance[(slice(None), *crop)]
    valid = scene.valid if crop is None else scene.valid[crop]
    values = refl[:, valid]
    low, high = REFLECTANCE_RANGE
    return int(np.count_nonzero((values < low) | (values > high))), values.size


def warn_if_out_of_range(n_out: int, n_total: int, name: str = "input") -> None:
    if n_total and n_out / n_total > OUT_OF_RANGE_WARN_FRACTION:
        warnings.warn(
            f"{name}: {100 * n_out / n_total:.1f}% of reflectance values fall outside "
            f"{REFLECTANCE_RANGE}; the +1000 offset handling or the input scaling may be wrong",
            ReflectanceWarning,
            stacklevel=2,
        )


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
    apply_offset: bool | None = None,
) -> Scene:
    """Read (a window of) one of the user's multi-band GeoTIFFs into a Scene.

    The baseline offset is decided from the N0xxx part of the file name unless
    `apply_offset` forces it on or off.
    """
    apply_offset = resolve_apply_offset(path, apply_offset)
    spectral_idx = [band_layout.index(b) + 1 for b in SPECTRAL_BANDS]
    scl_idx = band_layout.index(SCL_BAND) + 1
    with rasterio.open(path) as src:
        validate_user_tif(src, band_layout)
        dn = src.read(spectral_idx, window=window)
        scl = src.read(scl_idx, window=window)
    return normalize(dn, scl, apply_offset, invalid_scl)
