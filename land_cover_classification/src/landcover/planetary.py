"""Streaming Sentinel-2 L2A and ESA WorldCover windows from Microsoft Planetary Computer.

Only windowed COG reads are used; nothing is written to disk.
"""

from dataclasses import dataclass

import numpy as np
import planetary_computer
import pystac
import pystac_client
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform

from landcover.imagery import (
    SCL_BAND,
    SPECTRAL_BANDS,
    Scene,
    baseline_from_item_properties,
    needs_offset,
    normalize,
)

S2_COLLECTION = "sentinel-2-l2a"
WORLDCOVER_COLLECTION = "esa-worldcover"

# Stream COGs efficiently and keep GDAL's cache in memory only.
GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="3",
    GDAL_HTTP_RETRY_DELAY="2",
)


@dataclass
class Chip:
    scene: Scene  # chip plus `halo` pixels of context on every side
    crs: CRS
    transform: rasterio.Affine  # of the chip itself, without the halo
    halo: int = 0

    def crop(self, array: np.ndarray) -> np.ndarray:
        """Cut the halo off the trailing (H, W) axes of an array shaped like the scene."""
        if self.halo == 0:
            return array
        h = self.halo
        return array[..., h:-h, h:-h]


def open_catalog(stac_url: str) -> pystac_client.Client:
    return pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)


def find_scenes(
    catalog: pystac_client.Client, lon: float, lat: float, year: int, max_cloud: float
) -> list[pystac.Item]:
    """S2 L2A items covering the point in `year`, clearest (tile-level cloud cover) first."""
    search = catalog.search(
        collections=[S2_COLLECTION],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return sorted(search.items(), key=lambda it: it.properties["eo:cloud_cover"])


def read_s2_chip(
    item: pystac.Item,
    lon: float,
    lat: float,
    size: int,
    invalid_scl: tuple[int, ...],
    halo: int = 0,
) -> Chip | None:
    """Read a size x size 10 m chip centred on (lon, lat), plus `halo` pixels of context
    on every side. None if chip or halo fall off the tile."""
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(item.assets[SPECTRAL_BANDS[0]].href) as src:
            (x,), (y,) = warp_transform("EPSG:4326", src.crs, [lon], [lat])
            row, col = src.index(x, y)
            # Even offsets keep the window aligned with the 20 m SCL grid.
            row0 = (row - size // 2) // 2 * 2
            col0 = (col - size // 2) // 2 * 2
            outer = size + 2 * halo
            row0, col0 = row0 - halo, col0 - halo
            if row0 < 0 or col0 < 0 or row0 + outer > src.height or col0 + outer > src.width:
                return None
            window = Window(col0, row0, outer, outer)
            crs = src.crs
            chip_transform = window_transform(
                Window(col0 + halo, row0 + halo, size, size), src.transform
            )
            bounds = rasterio.windows.bounds(window, src.transform)

        dn = np.stack(
            [_read_window(item.assets[band].href, window) for band in SPECTRAL_BANDS]
        )
        with rasterio.open(item.assets[SCL_BAND].href) as scl_src:
            scl_window = from_bounds(*bounds, transform=scl_src.transform)
            scl = scl_src.read(
                1,
                window=scl_window,
                out_shape=(outer, outer),
                resampling=Resampling.nearest,
            )

    apply_offset = needs_offset(baseline_from_item_properties(item.properties))
    scene = normalize(dn, scl, apply_offset, invalid_scl)
    return Chip(scene=scene, crs=crs, transform=chip_transform, halo=halo)


def _read_window(href: str, window: Window) -> np.ndarray:
    with rasterio.open(href) as src:
        return src.read(1, window=window)


def read_worldcover(
    catalog: pystac_client.Client,
    crs: CRS,
    chip_transform: rasterio.Affine,
    size: int,
    year: int = 2021,
) -> np.ndarray:
    """Raw WorldCover codes reprojected (nearest neighbour) onto the chip grid; 0 = no-data."""
    left, top = chip_transform * (0, 0)
    right, bottom = chip_transform * (size, size)
    bbox = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
    items = [
        it
        for it in catalog.search(collections=[WORLDCOVER_COLLECTION], bbox=bbox).items()
        if f"_{year}_" in it.id
    ]
    out = np.zeros((size, size), dtype=np.uint8)
    with rasterio.Env(**GDAL_ENV):
        for item in items:
            with rasterio.open(item.assets["map"].href) as src:
                with WarpedVRT(
                    src,
                    crs=crs,
                    transform=chip_transform,
                    width=size,
                    height=size,
                    resampling=Resampling.nearest,
                    src_nodata=0,
                    nodata=0,
                ) as vrt:
                    tile = vrt.read(1)
            fill = out == 0
            out[fill] = tile[fill]
    return out
