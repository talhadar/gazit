"""Sea from the project's OSM land polygons (``land/land.parquet``): sea is whatever lies outside them."""
from __future__ import annotations

import logging

import shapely
from shapely.ops import unary_union

from landcover.paths import land_mask_extent_path, land_mask_path

from .raster import Grid, project

log = logging.getLogger("landcover_v3.land")


def land_polygons(bbox: tuple[float, float, float, float]) -> list:
    """Land polygons (lon/lat) intersecting ``bbox`` (west, south, east, north). Raises FileNotFoundError when the
    mask is missing or does not cover the box: sea cannot be told from unmapped land then, so no labels are made."""
    mask = land_mask_path()
    if not mask.exists():
        raise FileNotFoundError(f"land mask {mask} missing (scripts/build_land_mask.py); needed to label sea")
    cover = land_mask_extent_path().read_json()["bbox"]
    w, s, e, n = bbox
    if w < cover[0] or s < cover[1] or e > cover[2] or n > cover[3]:
        raise FileNotFoundError(f"land mask covers {cover}, which does not contain the tile box {list(bbox)}")
    import duckdb
    with mask.read() as local:
        rows = duckdb.connect().execute(
            "SELECT wkb FROM read_parquet(?) WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?",
            [str(local), w, e, s, n]).fetchall()
    return list(shapely.from_wkb([bytes(r[0]) for r in rows]))


def sea_geoms(land_lonlat: list, grid: Grid) -> list:
    """The sea of the tile as grid-CRS polygons: the tile rectangle minus the land (empty list: no sea)."""
    tile = shapely.box(*grid.bounds)
    land = unary_union(project(land_lonlat, "EPSG:4326", grid.crs)) if land_lonlat else shapely.Polygon()
    sea = tile.difference(land)
    return [] if sea.is_empty else [sea]
