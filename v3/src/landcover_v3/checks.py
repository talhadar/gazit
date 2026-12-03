"""WorldCover 2021 and Esri 2021 as a veto on ``other``: pixels these maps call cropland or built-up are removed from
``other`` (never given a positive label). Each source is read onto the tile grid (nearest neighbour; 0 = no data)."""
from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds

from landcover.paths import location

from .config import Config
from .raster import Grid

log = logging.getLogger("landcover_v3.checks")

WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{cell}_Map.tif")
# Esri / Impact Observatory 10 m nine-class LULC, one file per UTM zone + latitude band (Planetary Computer storage, anonymous SAS token).
# LANDCOVER_ESRI_URL overrides it (template with {zone_band}, {year}, {next_year}; used as given, no token).
ESRI_URL = "https://ai4edataeuwest.blob.core.windows.net/io-lulc/nine-class/{zone_band}_{year}0101-{next_year}0101.tif"
ESRI_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/io-lulc-9-class"
WORLDCOVER_YEAR = 2021


def worldcover_cells(bounds_wgs84: tuple[float, float, float, float]) -> list[str]:
    """3x3 degree WorldCover cell ids (SW corner) intersecting a lon/lat box."""
    w, s, e, n = bounds_wgs84
    return [f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            for lat in range(math.floor(s / 3) * 3, math.ceil(n / 3) * 3, 3)
            for lon in range(math.floor(w / 3) * 3, math.ceil(e / 3) * 3, 3)]


@contextmanager
def _open(url: str):
    if url.startswith("s3://"):
        with location(url).read() as p, rasterio.open(p) as src:
            yield src
    else:
        with rasterio.open(url) as src:
            yield src


def read_aligned(urls: list[str], grid: Grid) -> np.ndarray:
    """uint8 codes on the grid; later files only fill gaps; 0 where no file has data."""
    out = np.zeros(grid.shape, np.uint8)
    for url in urls:
        with _open(url) as src:
            tmp = np.zeros(grid.shape, np.uint8)
            reproject(rasterio.band(src, 1), tmp, dst_transform=grid.transform, dst_crs=grid.crs,
                      resampling=Resampling.nearest, src_nodata=0 if src.nodata is None else src.nodata, dst_nodata=0)
        np.copyto(out, tmp, where=(out == 0) & (tmp != 0))
    return out


def _esri_token() -> str:
    import requests
    r = requests.get(ESRI_TOKEN_URL, timeout=30)
    r.raise_for_status()
    return r.json()["token"]


def read_check_codes(tile: str, grid: Grid, cfg: Config) -> dict[str, np.ndarray]:
    """Original codes of both maps on the tile grid: ``{"worldcover": uint8, "esri": uint8}``."""
    bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    wc = read_aligned([WORLDCOVER_URL.format(cell=c) for c in worldcover_cells(bounds)], grid)
    override = os.environ.get("LANDCOVER_ESRI_URL")
    url = (override or ESRI_URL).format(zone_band=tile[:3], year=cfg.year, next_year=cfg.year + 1)
    if not override:
        url += "?" + _esri_token()
    return {"worldcover": wc, "esri": read_aligned([url], grid)}


def check_masks(codes: dict[str, np.ndarray], cfg: Config) -> np.ndarray:
    """uint8 (2, H, W): worldcover / esri says cropland or built-up (1) or not (0; also where the map has no data)."""
    rules = cfg.labels.other_check
    return np.stack([np.isin(codes["worldcover"], rules.worldcover), np.isin(codes["esri"], rules.esri)]).astype(np.uint8)
