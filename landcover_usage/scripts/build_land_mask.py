"""Build the land mask used to cut sea out of place outlines (ui/src/landcover_ui/places.py).

Source: OSM land polygons, split, WGS84 (~930 MB zip), one-time download:
  https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip

Usage:
  uv run python scripts/build_land_mask.py data/land/land-polygons-split-4326.zip [--out data/land/land.parquet]

Keeps the polygons that intersect the tile grid's bounding box (+ margin) and writes them as WKB with a
per-polygon bbox, plus ``land.json`` next to it holding the covered bounding box. Needs the DuckDB
``spatial`` extension (installed on first run, needs internet).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.aoi import load_grid  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

MARGIN_DEG = 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/land/land.parquet"))
    a = ap.parse_args()
    minx, miny, maxx, maxy = unary_union([t.geometry for t in load_grid()]).bounds
    minx, miny, maxx, maxy = minx - MARGIN_DEG, miny - MARGIN_DEG, maxx + MARGIN_DEG, maxy + MARGIN_DEG
    a.out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    src = f"/vsizip/{a.zip.resolve()}/land-polygons-split-4326/land_polygons.shp"
    con.execute(f"""
        COPY (
          SELECT ST_AsWKB(geom) AS wkb, ST_XMin(geom) AS minx, ST_YMin(geom) AS miny,
                 ST_XMax(geom) AS maxx, ST_YMax(geom) AS maxy
          FROM ST_Read('{src}')
          WHERE ST_Intersects(geom, ST_MakeEnvelope({minx}, {miny}, {maxx}, {maxy}))
        ) TO '{a.out}' (FORMAT parquet)""")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{a.out}')").fetchone()[0]
    a.out.with_suffix(".json").write_text(json.dumps({"bbox": [minx, miny, maxx, maxy]}), encoding="utf-8")
    print(f"wrote {n} land polygons to {a.out}")


if __name__ == "__main__":
    main()
