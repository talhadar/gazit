"""Label raster for one tile from OSM. Tracer scope: building only.

``label`` is uint8: the building code where the footprint fraction >= ``building_min_fraction``,
``classes.nodata`` everywhere else (the other classes arrive in later phases). The footprint fraction
(share of each pixel covered, on a ``supersample`` x ``supersample`` sub-pixel grid, overlaps counted
once) is stored beside it. The label raster carries the fingerprint and is written last.
"""
from __future__ import annotations

import logging

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from shapely import STRtree

from .config import Config
from .osm import fetch_buildings
from .paths import building_fraction_path, label_path
from .raster import Grid, stored_hash, tile_grid, write_cog

log = logging.getLogger("landcover_v3.labels")

BLOCK_ROWS = 256


def project(geoms: list, src_crs, dst_crs) -> list:
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def fn(xy):
        x, y = tr.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])

    return list(shapely.transform(np.array(geoms, dtype=object), fn))


def footprint_fraction(geoms: list, grid: Grid, supersample: int = 4, block_rows: int = BLOCK_ROWS) -> np.ndarray:
    """float32 (H, W) area fraction covered by ``geoms`` (already in the grid CRS), 0..1."""
    H, W = grid.shape
    s = supersample
    geoms = [g for g in shapely.make_valid(np.array(geoms, dtype=object)) if g is not None and not g.is_empty]
    out = np.zeros((H, W), np.float32)
    if not geoms:
        return out
    tree = STRtree(geoms)
    left, _, right, top = grid.bounds
    for r0 in range(0, H, block_rows):
        h = min(block_rows, H - r0)
        y_top = top + grid.transform.e * r0
        y_bot = y_top + grid.transform.e * h
        hit = tree.query(shapely.box(left, y_bot, right, y_top))
        if not len(hit):
            continue
        tf = grid.transform @ Affine.translation(0, r0) @ Affine.scale(1 / s)
        fine = rasterize([(geoms[i], 1) for i in hit], out_shape=(h * s, W * s), transform=tf,
                         fill=0, dtype="uint8")
        out[r0:r0 + h] = fine.reshape(h, s, W, s).mean(axis=(1, 3))
    return out


def building_label(fraction: np.ndarray, cfg: Config) -> np.ndarray:
    label = np.full(fraction.shape, cfg.classes.nodata, np.uint8)
    label[fraction >= cfg.labels.building_min_fraction] = cfg.classes.codes["building"]
    return label


def build_labels(tile: str, cfg: Config, grid: Grid | None = None, force: bool = False, session=None):
    """Write the building fraction and label rasters of a tile; returns their refs.

    Idempotent: skipped when the stored fingerprint matches (snapshot, tags, thresholds, class codes);
    rebuilt otherwise or with ``force``. Raises OsmError before writing anything if OSM data is incomplete.
    """
    year = cfg.year
    frac_p, lab_p = building_fraction_path(tile, year), label_path(tile, year)
    fp = cfg.label_fingerprint()
    if not force and frac_p.exists() and lab_p.exists() and stored_hash(lab_p) == fp:
        log.info("%s: labels exist (fingerprint %s), skipping", tile, fp)
        return frac_p, lab_p
    grid = grid or tile_grid(tile, year)
    bbox = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    feats = fetch_buildings(cfg, tile, bbox, session=session)
    geoms = [shapely.geometry.shape(f["geometry"]) for f in feats if f.get("geometry")]
    fraction = footprint_fraction(project(geoms, "EPSG:4326", grid.crs), grid, cfg.labels.supersample)
    label = building_label(fraction, cfg)
    write_cog(frac_p, fraction, grid, ["building_fraction"], dtype="float32")
    write_cog(lab_p, label, grid, ["label"], nodata=cfg.classes.nodata,
              tags={"inputs_hash": fp, "osm_snapshot": cfg.osm.snapshot,
                    "classes": ",".join(f"{k}={v}" for k, v in cfg.classes.codes.items())})
    log.info("%s: %d footprints; building %.2f%% of pixels", tile, len(geoms),
             100 * float((label == cfg.classes.codes["building"]).mean()))
    return frac_p, lab_p
