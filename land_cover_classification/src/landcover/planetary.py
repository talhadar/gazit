"""Streaming Sentinel-2 L2A and ESA WorldCover windows from Microsoft Planetary Computer.

Only windowed COG reads are used; nothing is written to disk.
"""

import math
import threading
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

from landcover.classes import NODATA, NUM_CLASSES, map_worldcover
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


def chip_clear_fraction(
    scl_href: str,
    lon: float,
    lat: float,
    size: int,
    invalid_scl: tuple[int, ...],
    halo: int = 0,
) -> float | None:
    """Fraction of the chip footprint that is SCL-valid (not cloud, shadow, cirrus,
    saturated or no-data), from a read of the 20 m SCL band only. The footprint is the one
    `read_s2_chip` reads; None if it (or its halo) falls off the tile."""
    with rasterio.Env(**GDAL_ENV), rasterio.open(scl_href) as src:
        (x,), (y,) = warp_transform("EPSG:4326", src.crs, [lon], [lat])
        t = src.transform
        # Row/column on the 10 m grid, which shares its origin with the 20 m SCL grid.
        col10 = math.floor((x - t.c) / t.a * 2)
        row10 = math.floor((y - t.f) / t.e * 2)
        col0 = (col10 - size // 2) // 2 * 2
        row0 = (row10 - size // 2) // 2 * 2
        if (
            row0 - halo < 0
            or col0 - halo < 0
            or row0 + size + halo > src.height * 2
            or col0 + size + halo > src.width * 2
        ):
            return None
        scl = src.read(1, window=Window(col0 // 2, row0 // 2, size // 2, size // 2))
    return float(1.0 - np.isin(scl, invalid_scl).mean())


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


class WorldCoverFractions:
    """Class fractions (Other, Agricultural, Built-up, Water) of a chip footprint around a
    point, from a coarse read of the WorldCover tile. None where there is no land.

    Reads are decimated, so they hit the COG overviews and stay cheap. Thread-safe.
    """

    TILE_DEG = 3  # WorldCover is distributed in 3 x 3 degree tiles

    def __init__(
        self,
        catalog: pystac_client.Client,
        chip_size: int,
        min_land_fraction: float,
        year: int = 2021,
        grid: int = 32,
    ):
        self._catalog = catalog
        self._half_m = chip_size * 10 / 2
        self._min_land = min_land_fraction
        self._year = year
        self._grid = grid
        self._hrefs: dict[tuple[int, int], str | None] = {}
        self._lock = threading.Lock()

    def _href(self, lon: float, lat: float) -> str | None:
        key = (math.floor(lon / self.TILE_DEG), math.floor(lat / self.TILE_DEG))
        with self._lock:
            if key not in self._hrefs:
                items = [
                    it
                    for it in self._catalog.search(
                        collections=[WORLDCOVER_COLLECTION], intersects={"type": "Point", "coordinates": [lon, lat]}
                    ).items()
                    if f"_{self._year}_" in it.id
                ]
                self._hrefs[key] = items[0].assets["map"].href if items else None
            return self._hrefs[key]

    def __call__(self, lon: float, lat: float) -> tuple[float, ...] | None:
        href = self._href(lon, lat)
        if href is None:
            return None
        dlat = self._half_m / 111_320
        dlon = dlat / math.cos(math.radians(lat))
        with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
            window = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform)
            codes = src.read(
                1,
                window=window,
                out_shape=(self._grid, self._grid),
                resampling=Resampling.nearest,
                boundless=True,
                fill_value=0,
            )
        land = codes != 0
        if land.mean() < self._min_land:
            return None
        classes = map_worldcover(codes[land])
        classes = classes[classes != NODATA]
        if classes.size == 0:
            return None
        return tuple(np.bincount(classes, minlength=NUM_CLASSES) / classes.size)
