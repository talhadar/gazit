"""Compact, georeferenced natural-colour previews of Sentinel-2 mosaics."""
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely.geometry.base import BaseGeometry

from .composite_core import QUALITY_NODATA
from .composite_io import BAND_NAMES
from .mosaic import polygon_mask, project_geometry
from .storage import as_ref

PREVIEW_SUFFIX = "_sentinel.tif"
PREVIEW_NAMES = ("B04", "B03", "B02", "src_day", "quality")
PREVIEW_MAX_PX = 2048
RGB_BANDS = [BAND_NAMES.index(name) + 1 for name in PREVIEW_NAMES[:3]]


def natural_colour(rgb: np.ndarray) -> np.ndarray:
    """Fixed reflectance stretch so that the same colour means the same thing across months."""
    return np.rint(255 * np.sqrt(np.clip(rgb.astype(np.float32) / 3000, 0, 1))).astype(np.uint8)


def write_preview(image: Path, out: Path, *, aoi: BaseGeometry | None = None, window: Window | None = None) -> None:
    """Save RGB, acquisition day and quality, bounded to 2048 pixels on the long side."""
    with rasterio.open(image) as src:
        if src.count != len(BAND_NAMES) or src.crs is None:
            raise ValueError(f"{image.name}: expected a georeferenced Sentinel-2 composite")
        window = window or Window(0, 0, src.width, src.height)
        scale = max(1.0, max(window.width, window.height) / PREVIEW_MAX_PX)
        width, height = max(1, round(window.width / scale)), max(1, round(window.height / scale))
        data = src.read([*RGB_BANDS, 6, 7], window=window, out_shape=(5, height, width), resampling=Resampling.nearest)
        transform = src.window_transform(window) @ Affine.scale(window.width / width, window.height / height)
        crs = src.crs
    valid = data[4] != QUALITY_NODATA
    if aoi is not None:
        epsg = crs.to_epsg()
        if epsg is None:
            raise ValueError(f"{image.name}: no EPSG code for the polygon mask")
        valid &= polygon_mask(project_geometry(aoi, 4326, epsg), transform, height, width)
    with as_ref(out).write() as staged:
        with rasterio.open(staged, "w", driver="GTiff", width=width, height=height, count=5,
                           dtype="uint8", transform=transform, crs=crs, compress="deflate",
                           tiled=True, blockxsize=256, blockysize=256) as dst:
            dst.write(np.where(valid, natural_colour(data[:3]), 0).astype(np.uint8), indexes=[1, 2, 3])
            dst.write(np.where(valid, data[3], 0).astype(np.uint8), 4)
            dst.write(np.where(valid, data[4], QUALITY_NODATA).astype(np.uint8), 5)
            dst.descriptions = PREVIEW_NAMES
