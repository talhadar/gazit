"""Build the land mask used to cut sea out of place outlines (ui/src/landcover_ui/places.py).

Source: OSM land polygons, split, WGS84 (~930 MB zip), one-time download:
  https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip

Usage:
  uv run python scripts/build_land_mask.py path/to/land-polygons-split-4326.zip

Publishes both to the ``land`` kind of the active storage (LANDCOVER_STORAGE), local or S3.

Keeps the polygons that intersect the tile grid's bounding box (+ margin) and writes them as WKB with a
per-polygon bbox, plus ``land.json`` next to it holding the covered bounding box. Needs the DuckDB
``spatial`` extension (installed on first run, needs internet).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.aoi import load_grid  # noqa: E402
from landcover.paths import land_mask_extent_path, land_mask_path  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

MARGIN_DEG = 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    a = ap.parse_args()
    minx, miny, maxx, maxy = unary_union([t.geometry for t in load_grid()]).bounds
    minx, miny, maxx, maxy = minx - MARGIN_DEG, miny - MARGIN_DEG, maxx + MARGIN_DEG, maxy + MARGIN_DEG
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    src = f"/vsizip/{a.zip.resolve()}/land-polygons-split-4326/land_polygons.shp"
    with land_mask_path().write() as out:
        con.execute(f"""
            COPY (
              SELECT ST_AsWKB(geom) AS wkb, ST_XMin(geom) AS minx, ST_YMin(geom) AS miny,
                     ST_XMax(geom) AS maxx, ST_YMax(geom) AS maxy
              FROM ST_Read('{src}')
              WHERE ST_Intersects(geom, ST_MakeEnvelope({minx}, {miny}, {maxx}, {maxy}))
            ) TO '{out}' (FORMAT parquet)""")
        n = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    land_mask_extent_path().write_json({"bbox": [minx, miny, maxx, maxy]})
    print(f"wrote {n} land polygons to {land_mask_path()}")


if __name__ == "__main__":
    main()
