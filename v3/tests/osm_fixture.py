"""A tiny OSM extract and tile grid for the label tests (buildings placed in 36RUV's UTM grid)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import osmium
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from landcover_v3.composite_io import BAND_NAMES
from landcover_v3.grid import tile_footprint
from landcover_v3.paths import composite_path

X0, Y0 = 357000.0, 3430000.0          # top-left corner of the test grid (inside 36RUV), 10 m pixels
SIZE = 40
_to_lonlat = Transformer.from_crs(32636, 4326, always_xy=True).transform


def lonlat(col: float, row: float) -> tuple[float, float]:
    """Pixel-unit position in the test grid -> (lon, lat)."""
    return _to_lonlat(X0 + col * 10, Y0 - row * 10)


def square(col0: float, row0: float, col1: float, row1: float) -> list[tuple[float, float]]:
    return [lonlat(col0, row0), lonlat(col1, row0), lonlat(col1, row1), lonlat(col0, row1)]


# Pixel (10..12, 10..12) is >= 0.5 covered, the ring right/below it is partly covered (0 < coverage < 0.5).
HOUSE = ("house", square(10.25, 10.25, 13.25, 13.25))
BUILDINGS_COUNTED = 9
BUILDINGS_PARTIAL = 7


def line(col0: float, row0: float, col1: float, row1: float) -> list[tuple[float, float]]:
    return [lonlat(col0, row0), lonlat(col1, row1)]


def write_pbf(path: Path, buildings: list[tuple[str, list[tuple[float, float]]]],
              features: list[tuple[dict, list[tuple[float, float]]]] | None = None, box=None) -> None:
    """Closed ways tagged ``building=<value>``, plus ``features`` (tags, coordinates; closed if the ring repeats
    its first point or is given as a square), and one untagged way that must be ignored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nid = 1
    items = [({"building": v}, ring, True) for v, ring in buildings]
    items += [(tags, pts, len(pts) > 2) for tags, pts in features or []]
    items.append(({"landuse": "brownfield"}, square(30, 30, 33, 33), True))
    header = osmium.io.Header()
    if box is not False:     # the extract's header bounding box; default: tile 36RUV's footprint
        x0, y0, x1, y1 = box or tile_footprint("36RUV").buffer(0.01).bounds
        header.add_box(osmium.osm.Box(osmium.osm.Location(x0, y0), osmium.osm.Location(x1, y1)))
    with osmium.SimpleWriter(str(path), overwrite=True, header=header) as w:
        ways = []
        for tags, pts, closed in items:
            ids = []
            for lon, lat in pts:
                w.add_node(osmium.osm.mutable.Node(id=nid, location=(lon, lat)))
                ids.append(nid)
                nid += 1
            ways.append((tags, ids + ids[:1] if closed else ids))
        for i, (tags, refs) in enumerate(ways, 1):
            w.add_way(osmium.osm.mutable.Way(id=i, nodes=refs, tags=tags))


def write_composite(tile: str = "36RUV", year: int = 2026, month: int = 1) -> None:
    """A minimal composite that provides the tile's grid (40 x 40 px at 10 m)."""
    with composite_path(tile, year, month).write() as p, rasterio.open(
            p, "w", driver="GTiff", height=SIZE, width=SIZE, count=len(BAND_NAMES), dtype="int16",
            crs="EPSG:32636", transform=from_origin(X0, Y0, 10, 10)) as d:
        d.write(np.full((len(BAND_NAMES), SIZE, SIZE), 800, np.int16))
        for i, n in enumerate(BAND_NAMES, 1):
            d.set_band_description(i, n)
