"""
Resample all Sentinel-2 bands found in a folder (any native resolution:
10m, 20m, 60m) plus SCL, to a common target resolution, and stack them into
a single GeoTIFF.

Both Copernicus JPEG2000 (``.jp2``) and LandCoverNet GeoTIFF (``.tif``/
``.tiff``) chips are accepted, so the same resample-and-stack engine serves
inference tiles and training chips alike.

Expects filenames like:
    B02_10m.jp2
    B03_10m.jp2
    B04_10m.jp2
    B08_10m.jp2
    B05_20m.jp2
    B11_20m.jp2
    SCL_20m.jp2
    B01_60m.jp2
    ...

A tile/date prefix is also fine, e.g.:
    T36SYB_20260101T081341_B02_10m.jp2
    28QDE_00_20180413_B02_10m.tif

Adjust FILENAME_PATTERN below if your files are named differently.
"""

import os
import re
import glob

import numpy as np
import rasterio
from rasterio.enums import Resampling

# Extensions we treat as band rasters (Copernicus JP2, LandCoverNet GeoTIFF).
BAND_EXTENSIONS = (".jp2", ".tif", ".tiff")

# Matches: [optional prefix_]BAND_(RES)m.(jp2|tif|tiff)
FILENAME_PATTERN = re.compile(
    r"(?:^|_)(?P<band>B\w{2}|SCL|TCI|AOT|WVP|CLD|SNW)_(?P<res>\d+)m\.(?:jp2|tiff?)$",
    re.IGNORECASE,
)

DEFAULT_TARGET_RESOLUTION = 50  # meters, used only if target_resolution not given

# Bands that are categorical/classification masks, not continuous values.
# These must use nearest-neighbor resampling, never averaging.
CATEGORICAL_BANDS = {"SCL", "CLD", "SNW", "MSK_CLASSI"}

# Preferred display/stack order for known bands. Anything not listed here
# (unlikely, but e.g. a future band) is appended afterward, sorted alphabetically.
KNOWN_BAND_ORDER = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
    "SCL", "TCI", "AOT", "WVP", "CLD", "SNW",
]


def _order_bands(band_names):
    """Sort discovered bands into a sensible, consistent stack order."""
    known = [b for b in KNOWN_BAND_ORDER if b in band_names]
    unknown = sorted(b for b in band_names if b not in KNOWN_BAND_ORDER)
    return known + unknown


def _compute_target_grid(path, target_resolution):
    """Compute the output width/height/transform for a given band file at
    the target resolution, based on that file's real-world extent."""
    with rasterio.open(path) as src:
        extent_x = src.width * src.transform.a
        extent_y = src.height * abs(src.transform.e)

        new_width = max(1, round(extent_x / target_resolution))
        new_height = max(1, round(extent_y / target_resolution))

        new_transform = src.transform * src.transform.scale(
            src.width / new_width,
            src.height / new_height,
        )
        profile = src.profile.copy()

    return new_width, new_height, new_transform, profile


def resample_band(path, band_name, target_resolution, out_width, out_height, out_transform):
    """Resample a single band to an explicit target grid size.

    The grid size is computed once (see _compute_target_grid) from a
    reference band and passed to every band, so all bands in the stack
    end up with identical dimensions regardless of their native resolution
    or independent rounding.

    Uses nearest-neighbor for categorical bands (e.g. SCL) always,
    averaging for continuous bands when downsampling, and bilinear for
    continuous bands when upsampling (target finer than source).
    """
    is_categorical = band_name.upper() in CATEGORICAL_BANDS

    with rasterio.open(path) as src:
        src_resolution = src.transform.a
        scale_factor = src_resolution / target_resolution  # >1 = downsampling

        if is_categorical:
            resampling_method = Resampling.nearest
        elif scale_factor < 1:
            resampling_method = Resampling.bilinear
        else:
            resampling_method = Resampling.average

        data = src.read(
            1,
            out_shape=(out_height, out_width),
            resampling=resampling_method,
        )

        profile = src.profile.copy()
        profile.update({
            "height": out_height,
            "width": out_width,
            "transform": out_transform,
        })

    return data, profile


def stack_tile_bands(
    tile_folder,
    target_resolution=None,
    output_folder=None,
    output_name=None,
):
    """
    Discover all Sentinel-2 bands (any native resolution) in a folder,
    resample each to a common target resolution, and stack them into a
    single GeoTIFF.

    Parameters
    ----------
    tile_folder : str
        Path to the folder containing the .jp2 band files.
    target_resolution : int or float, optional
        Output resolution in meters. Defaults to DEFAULT_TARGET_RESOLUTION
        (50m) if not provided.
    output_folder : str, optional
        Where to write the output stack. Defaults to tile_folder.
    output_name : str, optional
        Filename for the output stack. Defaults to "stack_{res}m.tif".

    Returns
    -------
    str
        Path to the stacked GeoTIFF created.
    """
    if target_resolution is None:
        target_resolution = DEFAULT_TARGET_RESOLUTION

    if output_folder is None:
        output_folder = tile_folder
    os.makedirs(output_folder, exist_ok=True)

    if output_name is None:
        res_label = str(target_resolution).rstrip("0").rstrip(".") if isinstance(target_resolution, float) else str(target_resolution)
        output_name = f"stack_{res_label}m.tif"

    band_files = []
    for ext in BAND_EXTENSIONS:
        band_files.extend(glob.glob(os.path.join(tile_folder, f"*{ext}")))
    if not band_files:
        raise FileNotFoundError(
            f"No band rasters ({', '.join(BAND_EXTENSIONS)}) found in {tile_folder}"
        )

    # map band name -> file path (all bands found, any resolution)
    band_paths = {}
    for path in band_files:
        match = FILENAME_PATTERN.search(os.path.basename(path))
        if not match:
            print(f"Skipping (doesn't match expected pattern): {path}")
            continue
        band = match.group("band").upper()
        if band in band_paths:
            print(f"Warning: duplicate band {band} found, keeping first match: {band_paths[band]}")
            continue
        band_paths[band] = path

    if not band_paths:
        raise ValueError("No files matched the expected Sentinel-2 filename pattern.")

    band_order = _order_bands(band_paths.keys())

    # Use the highest-resolution (smallest pixel size) band as the reference
    # for the output grid, so all bands snap to one consistent width/height.
    def _native_res(band):
        with rasterio.open(band_paths[band]) as f:
            return f.transform.a

    reference_band = min(band_order, key=_native_res)
    out_width, out_height, out_transform, ref_profile = _compute_target_grid(
        band_paths[reference_band], target_resolution
    )

    resampled_bands = []
    profile = None

    for band in band_order:
        path = band_paths[band]
        data, band_profile = resample_band(
            path, band, target_resolution, out_width, out_height, out_transform
        )
        resampled_bands.append(data)

        if profile is None:
            profile = band_profile.copy()
            profile.update({
                "count": len(band_order),
                "driver": "GTiff",
                "compress": "deflate",
            })

    stack = np.stack(resampled_bands)

    out_path = os.path.join(output_folder, output_name)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
        for i, name in enumerate(band_order, start=1):
            dst.set_band_description(i, name)

    print(f"Wrote {out_path} at {target_resolution}m with bands: {band_order}")
    return out_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python stack_tile_bands.py <tile_folder> [target_resolution] [output_folder]")
        sys.exit(1)

    tile_folder = sys.argv[1]
    target_resolution = float(sys.argv[2]) if len(sys.argv) > 2 else None
    output_folder = sys.argv[3] if len(sys.argv) > 3 else None

    result = stack_tile_bands(tile_folder, target_resolution, output_folder)
    print(f"\nDone. Created: {result}")
