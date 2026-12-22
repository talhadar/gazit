"""Generate the committed Sentinel-2 tile grid GeoJSON from ESA's official tiling-grid KML.

Source (ESA SentiWiki, "Sentinel-2 tiling grid kml"; a .zip holding the .kml, ~100 MB unpacked):
  https://sentiwiki.copernicus.eu/web/s2-products

Usage:
  uv run python scripts/make_tile_grid.py GRID.kml_or_zip [--bbox 32 12 60 38] [--out PATH]

Keeps tiles whose footprints intersect the bbox (lon/lat, degrees) and overlap land by a
positive area in the project's WGS84 OSM land mask. A tile is also dropped if its mapped land
is fully covered by the other remaining tiles. Each feature carries
``tile`` (e.g. "36RUV") and ``epsg`` (the tile's UTM zone, e.g. 32636); geometry is the tile's
footprint in WGS84. Antimeridian-crossing tiles (whose footprint wraps the globe in the KML) are skipped.
Pass an existing grid GeoJSON instead of KML to prune that grid.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pyarrow.parquet as pq
from shapely import STRtree, from_wkb, intersection, union_all, wkt
from shapely.geometry import box, mapping, shape

DEFAULT_BBOX = (32.0, 12.0, 60.0, 38.0)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "src" / "landcover" / "data" / "tile_grid.geojson"
DEFAULT_MASK = ROOT / "data" / "land" / "land.parquet"
_FIELD = re.compile(r"<b>(TILE_ID|EPSG|LL_WKT)</b></font></td><td[^>]*>\s*<font[^>]*>(.*?)</font>", re.S)
_KML = "{http://www.opengis.net/kml/2.2}"


def _open_kml(path: Path):
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.lower().endswith(".kml"))
        return zf.open(name)
    return open(path, "rb")


def iter_tiles(path: Path):
    """Yield (tile, epsg, footprint geometry in lon/lat) for every placemark in the KML."""
    with _open_kml(path) as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != _KML + "Placemark":
                continue
            desc = el.findtext(_KML + "description") or ""
            f = dict(_FIELD.findall(desc))
            if {"TILE_ID", "EPSG", "LL_WKT"} <= f.keys():
                yield f["TILE_ID"].strip(), int(f["EPSG"]), wkt.loads(f["LL_WKT"])
            el.clear()


def build_grid(path: Path, bbox: tuple[float, float, float, float]) -> dict:
    window = box(*bbox)
    feats = {}
    for tile, epsg, geom in iter_tiles(path):
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.bounds[2] - geom.bounds[0] > 10:  # antimeridian tile: its LL_WKT wraps around the globe
            continue
        if geom.intersects(window) and tile not in feats:
            feats[tile] = {
                "type": "Feature",
                "properties": {"tile": tile, "epsg": epsg},
                "geometry": json.loads(json.dumps(mapping(geom), default=float)),
            }
    return {"type": "FeatureCollection", "bbox": list(bbox),
            "features": [feats[k] for k in sorted(feats)]}


def prune_grid(grid: dict, mask: Path) -> dict:
    extent = box(*json.loads(mask.with_suffix(".json").read_text(encoding="utf-8"))["bbox"])
    wkb = pq.read_table(mask, columns=["wkb"])["wkb"].to_numpy()
    land = STRtree(from_wkb(wkb))
    if not len(land):
        raise ValueError(f"{mask}: land mask has no polygons")
    features = grid["features"]
    footprints = [shape(f["geometry"]) for f in features]
    patches = []
    for feature, footprint in zip(features, footprints):
        if not extent.covers(footprint):
            raise ValueError(f"{mask}: land mask does not cover tile {feature['properties']['tile']} in full")
        nearby = land.geometries.take(land.query(footprint, predicate="intersects"))
        patches.append(union_all(intersection(footprint, nearby)))

    tiles = STRtree(footprints)
    kept = {i for i, patch in enumerate(patches) if patch.area > 0}
    for i in sorted(kept, key=lambda i: (patches[i].area, features[i]["properties"]["tile"])):
        # Test against the remaining tiles, not tiles removed on earlier iterations.
        others = [footprints[j] for j in tiles.query(patches[i], predicate="intersects") if j != i and j in kept]
        if others and patches[i].difference(union_all(others)).area == 0:
            kept.remove(i)
    return {**grid, "features": [f for i, f in enumerate(features) if i in kept]}


def _round(obj, nd=6):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, (list, tuple)):
        return [_round(x, nd) for x in obj]
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", type=Path, help="ESA tiling grid .kml/.zip or existing .geojson")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                    help="bounding box for KML input only")
    ap.add_argument("--land-mask", type=Path, default=DEFAULT_MASK,
                    help="OSM land-mask parquet with an accompanying .json extent (default: data/land/land.parquet)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    try:
        if args.grid.suffix.lower() == ".geojson":
            if args.bbox is not None:
                ap.error("--bbox is only supported for KML input")
            grid = json.loads(args.grid.read_text(encoding="utf-8"))
        else:
            grid = build_grid(args.grid, tuple(args.bbox or DEFAULT_BBOX))
        total = len(grid["features"])
        grid = prune_grid(_round(grid), args.land_mask)
    except (OSError, ValueError, KeyError) as e:
        ap.error(str(e))
    if not grid["features"]:
        print("error: no tiles overlap land", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(grid, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(grid['features'])} of {total} tiles to {args.out} (removed sea-only and redundant tiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
