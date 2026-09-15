import os
import re
import glob
import numpy as np
import rasterio
from rasterio.enums import Resampling
import logging

# Matches: [optional prefix_]BAND_(RES)m.jp2
FILENAME_PATTERN = re.compile(
    r"(?:^|_)(?P<band>B\w{2}|SCL|TCI|AOT|WVP|CLD|SNW)_(?P<res>\d+)m\.jp2$",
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

    jp2_files = glob.glob(os.path.join(tile_folder, "*.jp2"))
    if not jp2_files:
        raise FileNotFoundError(f"No .jp2 files found in {tile_folder}")

    # map band name -> file path (all bands found, any resolution)
    band_paths = {}
    for path in jp2_files:
        match = FILENAME_PATTERN.search(os.path.basename(path))
        if not match:
            logging.debug(f"Skipping (doesn't match expected pattern): {path}")
            continue
        band = match.group("band").upper()
        if band in band_paths:
            logging.debug(f"Warning: duplicate band {band} found, keeping first match: {band_paths[band]}")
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
    out_width, out_height, out_transform, _ = _compute_target_grid(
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

    logging.debug(f"Wrote {out_path} at {target_resolution}m with bands: {band_order}")
    return out_path