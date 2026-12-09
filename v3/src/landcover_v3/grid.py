"""The Sentinel-2 tile grid: footprints (WGS84) and UTM zone of every tile in the region.

Data is the committed ``data/tile_grid.geojson`` (each feature: ``tile``, ``epsg``)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

GRID_PATH = Path(__file__).parent / "data" / "tile_grid.geojson"


@lru_cache(maxsize=1)
def _grid() -> dict[str, tuple[int, BaseGeometry]]:
    feats = json.loads(GRID_PATH.read_text())["features"]
    return {f["properties"]["tile"]: (int(f["properties"]["epsg"]), shape(f["geometry"])) for f in feats}


def known_tiles() -> frozenset[str]:
    return frozenset(_grid())


def tile_footprint(tile: str) -> BaseGeometry:
    """The tile's footprint in WGS84 lon/lat."""
    return _grid()[_require(tile)][1]


def tile_epsg(tile: str) -> int:
    """The EPSG code of the tile's UTM zone (e.g. 32636)."""
    return _grid()[_require(tile)][0]


def _require(tile: str) -> str:
    if tile not in _grid():
        raise KeyError(f"unknown tile {tile!r}: not in the tile grid")
    return tile
