"""Shared feature-composite core — the train/inference parity contract.

This is the ONE place the 8-column feature vector is constructed, so training
and inference can never drift. Given a chip's (or tile's) per-date bands + SCL,
it produces a 50m 8-band feature stack in the fixed contract order:

    [B02, B03, B04, B08, B11, NDVI, NDWI, NDBI]

Construction, per the PRD/plan contract:
  1. Per date: mask pixels with SCL, keeping only clear classes (4/5/6/7/11)
     and dropping cloud/shadow/cirrus (3/8/9/10) and everything else
     (0 nodata, 1 saturated, 2 dark). SCL is used ONLY to mask and is then
     discarded — it never becomes an output band or model feature.
  2. Harmonize each scene's DN to float reflectance: ``DN / 10000``, with the
     ``-1000`` BOA offset applied to post-baseline-04.00 (post-2022-01-25)
     scenes only, so 2018 LandCoverNet imagery and later Copernicus scenes
     share physical units.
  3. Per-pixel MEDIAN of B02/B03/B04/B08/B11 over the clear dates only.
  4. Resample the median composite to 50m (nan-aware 5x5 block mean over the
     native 10m grid). This is the continuous code path — categorical data
     (SCL, labels) is handled separately with nearest/mode elsewhere.
  5. Derive indices from the 50m composite bands:
        NDVI = (B08-B04)/(B08+B04)
        NDWI = (B03-B08)/(B03+B08)
        NDBI = (B11-B08)/(B11+B08)

A pixel with no clear observation all year has an undefined (NaN) composite
value — flagged, never faked. The number of defined children per 50m cell is
returned so downstream stages can build the valid-pixel mask.

Parity note: indices are computed from the *50m* median bands. Inference
(Phase 6) feeds this module scenes already resampled to 50m by
``stack_tile_bands`` and computes the median + indices at 50m identically, so
both sides apply the same formulas to the same-resolution median bands.
"""

from __future__ import annotations

import glob
import os
import warnings
from datetime import date

import numpy as np
import rasterio
from affine import Affine

from . import source

# --- feature contract --------------------------------------------------------
# Raw reflectance bands, in contract order, followed by the derived indices.
COMPOSITE_BANDS = list(source.FEATURE_BANDS)  # ["B02","B03","B04","B08","B11"]
INDEX_NAMES = ["NDVI", "NDWI", "NDBI"]
FEATURE_NAMES = COMPOSITE_BANDS + INDEX_NAMES  # the fixed 8-column vector
N_FEATURES = len(FEATURE_NAMES)  # 8

# --- SCL masking contract ----------------------------------------------------
# Keep only clear surface classes; drop clouds/shadow/cirrus and everything
# else (0 nodata, 1 saturated/defective, 2 dark-area pixels).
#   4=vegetation 5=bare-soil 6=water 7=unclassified 11=snow/ice
SCL_KEEP = frozenset({4, 5, 6, 7, 11})

# --- reflectance harmonization ----------------------------------------------
REFLECTANCE_SCALE = 10000.0
BOA_OFFSET = 1000.0  # subtracted from DN for post-baseline-04.00 scenes
# Sentinel-2 Processing Baseline 04.00 (which introduced the BOA offset)
# took effect 2022-01-25. Scenes on/after this date carry the offset.
BASELINE_04_00 = date(2022, 1, 25)

# 50m target over a 10m native grid -> 5x5 blocks.
DEFAULT_TARGET_RESOLUTION = 50.0

NODATA = np.float32("nan")


# --- scene date / baseline ---------------------------------------------------
def scene_date(name: str) -> date:
    """Parse the acquisition date (YYYYMMDD) out of a folder or file name."""
    for token in os.path.basename(name).replace(".", "_").split("_"):
        if len(token) == 8 and token.isdigit():
            return date(int(token[:4]), int(token[4:6]), int(token[6:8]))
    raise ValueError(f"No YYYYMMDD date found in {name!r}")


def needs_boa_offset(d: date) -> bool:
    """Whether a scene on date ``d`` carries the -1000 BOA reflectance offset."""
    return d >= BASELINE_04_00


def harmonize(dn: np.ndarray, apply_offset: bool) -> np.ndarray:
    """Convert raw uint DN to float reflectance, NaN where DN is 0 (nodata).

    ``(DN - offset) / 10000`` with ``offset = 1000`` for post-baseline scenes,
    else 0. DN==0 is Sentinel-2 nodata and becomes NaN.
    """
    out = dn.astype(np.float32)
    out[dn == 0] = np.nan
    offset = BOA_OFFSET if apply_offset else 0.0
    return (out - offset) / REFLECTANCE_SCALE


# --- scene reading -----------------------------------------------------------
def mask_and_harmonize(dn_bands, scl: np.ndarray, apply_offset: bool):
    """SCL-mask and harmonize a stack of raw-DN bands sharing one grid.

    The array-level core both stages funnel through, so the masking rule and
    reflectance harmonization are defined in exactly one place.

    Parameters
    ----------
    dn_bands : sequence of (H, W) arrays
        The ``len(COMPOSITE_BANDS)`` raw-DN band arrays, in ``COMPOSITE_BANDS``
        order, all on the same grid as ``scl``. Training passes native-10m
        LandCoverNet rasters; inference (Phase 6) passes bands already
        resampled to 50m by ``stack_tile_bands`` — same code, same rule.
    scl : (H, W) array
        The Scene Classification layer for the same date/grid.
    apply_offset : bool
        Whether this scene carries the -1000 BOA offset (post-baseline-04.00).

    Returns
    -------
    (5, H, W) float32 array of harmonized reflectance, NaN wherever the pixel
    was cloudy/nodata (SCL not in ``SCL_KEEP``) or the band DN was 0.
    """
    clear = np.isin(scl, list(SCL_KEEP))
    stack = np.empty((len(COMPOSITE_BANDS),) + clear.shape, dtype=np.float32)
    for i in range(len(COMPOSITE_BANDS)):
        refl = harmonize(dn_bands[i], apply_offset)
        refl[~clear] = np.nan
        stack[i] = refl
    return stack


def read_masked_scene(band_paths: dict, scl_path: str, apply_offset: bool):
    """Read one date's 5 bands + SCL from disk, then mask-and-harmonize them.

    Thin I/O wrapper over :func:`mask_and_harmonize` for the training path,
    where each band is a separate LandCoverNet GeoTIFF on the native 10m grid.

    Parameters
    ----------
    band_paths : dict
        Maps each band name in ``COMPOSITE_BANDS`` to its raster path.
    scl_path : str
        Path to the SCL raster for the same date/grid.
    apply_offset : bool
        Whether this scene carries the -1000 BOA offset (post-baseline-04.00).

    Returns
    -------
    (5, H, W) float32 array, harmonized reflectance with NaN wherever the pixel
    was cloudy/nodata (SCL not in ``SCL_KEEP``) or band DN was 0.
    """
    with rasterio.open(scl_path) as scl_src:
        scl = scl_src.read(1)
    dn_bands = []
    for band in COMPOSITE_BANDS:
        with rasterio.open(band_paths[band]) as src:
            dn_bands.append(src.read(1))
    return mask_and_harmonize(dn_bands, scl, apply_offset)


# --- chip enumeration --------------------------------------------------------
def list_chip_scenes(chip_dir: str):
    """List a chip's per-date scenes under ``<chip_dir>/S2``.

    Returns a list of ``(date_str, {band: path}, scl_path)`` for every date
    that has all 5 composite bands *and* SCL present, sorted by date.
    """
    s2_dir = os.path.join(chip_dir, "S2")
    scenes = []
    for date_dir in sorted(glob.glob(os.path.join(s2_dir, "*"))):
        if not os.path.isdir(date_dir):
            continue
        date_str = os.path.basename(date_dir).split("_")[-1]

        def asset(band):
            hits = glob.glob(os.path.join(date_dir, f"*_{band}_10m.tif"))
            return hits[0] if hits else None

        band_paths = {b: asset(b) for b in COMPOSITE_BANDS}
        scl_path = asset(source.MASK_BAND)
        if scl_path is None or any(v is None for v in band_paths.values()):
            continue
        scenes.append((date_str, band_paths, scl_path))
    return scenes


# --- median composite --------------------------------------------------------
def median_composite(scenes):
    """Per-pixel median of harmonized, SCL-masked bands over clear dates.

    Parameters
    ----------
    scenes : list of (date_str, band_paths, scl_path)
        As produced by ``list_chip_scenes``.

    Returns
    -------
    median : (5, H, W) float32
        Per-pixel median reflectance; NaN where no date was clear.
    clear_count : (H, W) int32
        Number of clear observations contributing to each pixel (0 => the
        composite is undefined there).
    """
    if not scenes:
        raise ValueError("no scenes to composite")

    per_date = []
    for date_str, band_paths, scl_path in scenes:
        apply_offset = needs_boa_offset(scene_date(date_str))
        per_date.append(read_masked_scene(band_paths, scl_path, apply_offset))

    return median_of(per_date)


def median_of(per_date):
    """Per-pixel median + clear-count over a list of masked (5, H, W) scenes.

    The temporal-reduction core shared by both stages: training feeds it
    native-10m masked scenes (via :func:`median_composite`), inference feeds it
    already-50m masked scenes, and both get the identical NaN-aware median.

    Returns
    -------
    median : (5, H, W) float32
        Per-pixel median reflectance; NaN where no date was clear.
    clear_count : (H, W) int32
        Number of clear observations per pixel (0 => undefined composite).
    """
    if not per_date:
        raise ValueError("no scenes to composite")

    cube = np.stack(per_date, axis=0)  # (T, 5, H, W)
    # clear_count: any of the 5 bands defined counts as a clear observation;
    # SCL masking sets all bands NaN together, so band 0 is representative.
    clear_count = np.sum(~np.isnan(cube[:, 0]), axis=0).astype(np.int32)

    with warnings.catch_warnings():
        # all-NaN slices (a pixel cloudy on every date) are expected; the
        # resulting NaN is the intended "undefined composite" flag.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(cube, axis=0).astype(np.float32)  # (5, H, W)

    return median, clear_count


# --- 10m -> 50m continuous resample -----------------------------------------
def _block_shape(length: int, factor: int) -> int:
    return length // factor


def block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    """Nan-aware mean over non-overlapping ``factor``x``factor`` blocks.

    Trailing rows/cols that don't fill a whole block are dropped, so the 50m
    grid uses the same 5x5 blocks as the categorical label coarsening and the
    two grids stay pixel-aligned. Works on (H, W) or (C, H, W).
    """
    if arr.ndim == 2:
        return block_mean(arr[None], factor)[0]

    c, h, w = arr.shape
    hb, wb = _block_shape(h, factor), _block_shape(w, factor)
    cropped = arr[:, : hb * factor, : wb * factor]
    blocks = cropped.reshape(c, hb, factor, wb, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(blocks, axis=(2, 4)).astype(np.float32)


def block_defined_count(clear_count: np.ndarray, factor: int) -> np.ndarray:
    """Count how many of each 50m cell's ``factor``x``factor`` children have a
    defined composite (>=1 clear observation)."""
    h, w = clear_count.shape
    hb, wb = _block_shape(h, factor), _block_shape(w, factor)
    cropped = (clear_count[: hb * factor, : wb * factor] > 0)
    return cropped.reshape(hb, factor, wb, factor).sum(axis=(1, 3)).astype(np.int32)


def scale_transform(transform: Affine, factor: int) -> Affine:
    """Return the transform for a grid coarsened by an integer ``factor``."""
    return transform * Affine.scale(factor, factor)


# --- index derivation --------------------------------------------------------
def _normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a - b) / denom
    out[denom == 0] = np.nan
    return out.astype(np.float32)


def compute_indices(bands: np.ndarray) -> np.ndarray:
    """Derive (NDVI, NDWI, NDBI) from a (5, H, W) [B02,B03,B04,B08,B11] stack."""
    b03, b04, b08, b11 = bands[1], bands[2], bands[3], bands[4]
    ndvi = _normalized_difference(b08, b04)
    ndwi = _normalized_difference(b03, b08)
    ndbi = _normalized_difference(b11, b08)
    return np.stack([ndvi, ndwi, ndbi], axis=0)


# --- top-level feature assembly ---------------------------------------------
def assemble_features(median_50m: np.ndarray) -> np.ndarray:
    """Stack the 5 median bands + 3 indices into the fixed 8-band vector.

    The single shared step both training and inference funnel through, so the
    feature vector's contents and order are defined in exactly one place.
    """
    indices = compute_indices(median_50m)
    return np.concatenate([median_50m, indices], axis=0).astype(np.float32)


def build_chip_features(chip_dir: str, target_resolution: float = DEFAULT_TARGET_RESOLUTION):
    """Build the 50m 8-band feature stack for one LandCoverNet chip.

    Returns
    -------
    features : (8, h, w) float32
        The fixed feature vector at ``target_resolution``.
    defined_count : (h, w) int32
        Per 50m-cell count of children with a defined composite (0 => write
        NoData / drop; used with label purity to build the valid mask).
    transform : affine.Affine
        Geotransform of the 50m grid.
    crs : rasterio.crs.CRS
    """
    scenes = list_chip_scenes(chip_dir)
    if not scenes:
        raise FileNotFoundError(f"no usable S2 scenes under {chip_dir}")

    with rasterio.open(scenes[0][2]) as ref:
        src_transform, crs, native_res = ref.transform, ref.crs, ref.transform.a

    factor = round(target_resolution / native_res)
    if factor < 1 or not np.isclose(factor * native_res, target_resolution):
        raise ValueError(
            f"target {target_resolution}m is not an integer multiple of native "
            f"{native_res}m"
        )

    median_10m, clear_count = median_composite(scenes)

    if factor == 1:
        median_50m = median_10m
        defined_count = (clear_count > 0).astype(np.int32)
        out_transform = src_transform
    else:
        median_50m = block_mean(median_10m, factor)
        defined_count = block_defined_count(clear_count, factor)
        out_transform = scale_transform(src_transform, factor)

    features = assemble_features(median_50m)
    return features, defined_count, out_transform, crs


# --- output ------------------------------------------------------------------
def write_features_geotiff(path: str, features: np.ndarray, transform: Affine, crs) -> str:
    """Write the 8-band feature stack as a float32 GeoTIFF (NoData = NaN),
    with each band described by its contract name."""
    _, h, w = features.shape
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": N_FEATURES,
        "height": h,
        "width": w,
        "transform": transform,
        "crs": crs,
        "nodata": NODATA,
        "compress": "deflate",
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(features)
        for i, name in enumerate(FEATURE_NAMES, start=1):
            dst.set_band_description(i, name)
    return path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m lcn.composite <chip_dir> [output.tif]")
        raise SystemExit(1)

    chip_dir = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(chip_dir, "features_50m.tif")

    features, defined, transform, crs = build_chip_features(chip_dir)
    write_features_geotiff(out_path, features, transform, crs)
    total = defined.size
    print(f"Wrote {out_path}  bands={FEATURE_NAMES}")
    print(f"  grid: {features.shape[2]}x{features.shape[1]} @ {transform.a:g}m  crs={crs}")
    print(f"  defined 50m cells (>=1 clear child): {int((defined > 0).sum())}/{total}")
