"""Fetch Overture Maps buildings, road/rail segments and land use for one tile, cached on disk.

One pinned release, queried by the tile's lon/lat bounding box with DuckDB straight from the public
S3 bucket (anonymous, no credentials). Results are cached per tile and release as GeoParquet-like
files (WKB geometry + a few attributes), so label rebuilds never re-download.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pyarrow.parquet as pq
import shapely

from landcover.paths import data_dir

log = logging.getLogger("landcover_v2.overture")

BUCKET = "s3://overturemaps-us-west-2/release"
# layer -> (theme, type, extra columns to keep)
LAYERS = {"buildings": ("buildings", "building", []),
          "segments": ("transportation", "segment", ["subtype", "class"]),
          "land_use": ("base", "land_use", ["subtype", "class"])}


class OvertureError(RuntimeError):
    pass


def cache_dir(release: str, tile: str) -> Path:
    return data_dir() / "overture" / release / tile


def layer_path(release: str, tile: str, layer: str) -> Path:
    return cache_dir(release, tile) / f"{layer}.parquet"


def _connect():
    import duckdb
    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2';")
    except Exception as e:
        raise OvertureError(f"could not load DuckDB spatial/httpfs extensions (needs network on first use): {e}") from e
    return con


def fetch_layer(release: str, tile: str, layer: str, bbox: tuple[float, float, float, float], con=None) -> Path:
    """Download one layer for the lon/lat box ``(west, south, east, north)`` unless already cached."""
    out = layer_path(release, tile, layer)
    if out.exists():
        log.info("%s %s: cached", tile, layer)
        return out
    theme, typ, cols = LAYERS[layer]
    w, s, e, n = bbox
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    select = ", ".join(["ST_AsWKB(geometry) AS geom", *cols])
    src = f"read_parquet('{BUCKET}/{release}/theme={theme}/type={typ}/*', hive_partitioning=1)"
    sql = (f"COPY (SELECT {select} FROM {src} WHERE bbox.xmin < {e} AND bbox.xmax > {w} "
           f"AND bbox.ymin < {n} AND bbox.ymax > {s}) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)")
    log.info("%s %s: querying Overture %s", tile, layer, release)
    try:
        (con or _connect()).execute(sql)
    except OvertureError:
        raise
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise OvertureError(f"{tile}: Overture {layer} query failed (network down, or release {release!r} "
                            f"does not exist?): {e}") from e
    tmp.replace(out)
    return out


def fetch_tile(release: str, tile: str, bbox: tuple[float, float, float, float]) -> dict[str, Path]:
    """All layers for a tile (cached). Raises OvertureError when unreachable or the tile has no buildings."""
    paths = {}
    con = None
    for layer in LAYERS:
        if not layer_path(release, tile, layer).exists() and con is None:
            con = _connect()
        paths[layer] = fetch_layer(release, tile, layer, bbox, con)
    if pq.ParquetFile(paths["buildings"]).metadata.num_rows == 0:
        raise OvertureError(f"{tile}: Overture release {release} has no building footprints in this tile")
    return paths


def read_layer(path: Path) -> tuple[list, dict[str, list]]:
    """(shapely geometries in lon/lat, {column: values}) of a cached layer."""
    t = pq.read_table(path)
    geoms = shapely.from_wkb(t.column("geom").to_numpy(zero_copy_only=False))
    attrs = {c: t.column(c).to_pylist() for c in t.column_names if c != "geom"}
    return list(geoms), attrs
