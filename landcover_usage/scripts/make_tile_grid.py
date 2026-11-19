"""Generate the committed Sentinel-2 tile grid GeoJSON from ESA's official tiling-grid KML.

Source (ESA SentiWiki, "Sentinel-2 tiling grid kml"; a .zip holding the .kml, ~100 MB unpacked):
  https://sentiwiki.copernicus.eu/web/s2-products

Usage:
  uv run python scripts/make_tile_grid.py GRID.kml_or_zip [--bbox 32 12 60 38] [--out PATH]

Keeps every tile whose footprint intersects the bbox (lon/lat, degrees). Each feature carries
``tile`` (e.g. "36RUV") and ``epsg`` (the tile's UTM zone, e.g. 32636); geometry is the tile's
footprint in WGS84. Antimeridian-crossing tiles (whose footprint wraps the globe in the KML) are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from shapely import wkt
from shapely.geometry import box, mapping

DEFAULT_BBOX = (32.0, 12.0, 60.0, 38.0)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src" / "landcover" / "data" / "tile_grid.geojson"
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
    ap.add_argument("kml", type=Path, help="ESA tiling grid .kml or the .zip containing it")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"), default=DEFAULT_BBOX)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    grid = build_grid(args.kml, tuple(args.bbox))
    if not grid["features"]:
        print("error: no tiles intersect the bbox", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_round(grid), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {len(grid['features'])} tiles to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
