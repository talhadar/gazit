"""Label raster for one tile from OSM: building and other_human_made (the other classes come in later phases).

Covered shares (on a ``supersample`` x ``supersample`` sub-pixel grid, overlaps counted once) are stored as
``building_fraction`` and ``other_human_made_fraction``. The label raster has two uint8 bands:
``label`` (training) and ``label_score`` (scoring). Precedence: building > other_human_made, each needing its
share >= its threshold. A pixel with some built cover but neither qualifying is *mixed*: ``nodata`` in the
training band, and in the scoring band whichever of building / other_human_made / uncovered holds most of it
(``nodata`` where uncovered wins, until the remaining classes exist). The label raster carries the
fingerprint and is written last.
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
from .osm import fetch_buildings, fetch_other_human_made
from .paths import building_fraction_path, label_path, other_human_made_fraction_path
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


def buffer_lines(lines: list, widths: list[float]) -> list:
    """Buffer projected line geometries to total width ``widths[i]`` metres."""
    return [g.buffer(w / 2) for g, w in zip(lines, widths)]


def other_human_made_geoms(osm: dict[str, list[dict]], cfg: Config, crs) -> list:
    """Buffered roads (width by highway class), buffered rail and area polygons, projected to ``crs``.
    Features of the wrong geometry type or a road class missing from the width table are dropped."""
    t = cfg.osm.other_human_made
    line_types = {"LineString", "MultiLineString"}
    poly_types = {"Polygon", "MultiPolygon"}

    def shapes(feats, types, widths=None):
        keep, ws = [], []
        for f in feats:
            g = f.get("geometry")
            if not g or g.get("type") not in types:
                continue
            if widths is not None:
                w = widths.get((f.get("properties") or {}).get("highway"))
                if w is None:
                    continue
                ws.append(w)
            keep.append(shapely.geometry.shape(g))
        return keep, ws

    roads, rw = shapes(osm["roads"], line_types, t.road_widths)
    rail, _ = shapes(osm["rail"], line_types)
    areas, _ = shapes(osm["areas"], poly_types)
    out = buffer_lines(project(roads, "EPSG:4326", crs), rw)
    out += buffer_lines(project(rail, "EPSG:4326", crs), [t.rail_width] * len(rail))
    return out + project(areas, "EPSG:4326", crs)


def compose_labels(building_frac: np.ndarray, ohm_frac: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """(train, score) uint8 label bands from the two cover shares; see the module docstring."""
    c, nd = cfg.classes.codes, cfg.classes.nodata
    b = building_frac
    o = np.minimum(ohm_frac, 1 - b)  # infrastructure under a building counts once, for the building
    is_b = b >= cfg.labels.building_min_fraction
    is_o = ~is_b & (o >= cfg.labels.other_human_made_min_fraction)
    train = np.full(building_frac.shape, nd, np.uint8)
    train[is_b] = c["building"]
    train[is_o] = c["other_human_made"]
    rest = np.clip(1 - b - o, 0, 1)
    mixed = ~is_b & ~is_o & ((b > 0) | (o > 0))
    score = train.copy()
    score[mixed & (b >= o) & (b > rest)] = c["building"]
    score[mixed & (o > b) & (o > rest)] = c["other_human_made"]
    return train, score


def build_labels(tile: str, cfg: Config, grid: Grid | None = None, force: bool = False, session=None):
    """Write the fraction and label rasters of a tile; returns (building fraction, label) refs.

    Idempotent: skipped when the stored fingerprint matches (snapshot, tags, widths, thresholds, class codes);
    rebuilt otherwise or with ``force``. Raises OsmError before writing anything if OSM data is incomplete.
    """
    year = cfg.year
    frac_p, ohm_p, lab_p = (building_fraction_path(tile, year), other_human_made_fraction_path(tile, year),
                            label_path(tile, year))
    fp = cfg.label_fingerprint()
    if not force and frac_p.exists() and ohm_p.exists() and lab_p.exists() and stored_hash(lab_p) == fp:
        log.info("%s: labels exist (fingerprint %s), skipping", tile, fp)
        return frac_p, lab_p
    grid = grid or tile_grid(tile, year)
    bbox = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    feats = fetch_buildings(cfg, tile, bbox, session=session)
    osm = fetch_other_human_made(cfg, tile, bbox, session=session)
    geoms = [shapely.geometry.shape(f["geometry"]) for f in feats if f.get("geometry")]
    b_frac = footprint_fraction(project(geoms, "EPSG:4326", grid.crs), grid, cfg.labels.supersample)
    o_geoms = other_human_made_geoms(osm, cfg, grid.crs)
    o_frac = footprint_fraction(o_geoms, grid, cfg.labels.supersample)
    train, score = compose_labels(b_frac, o_frac, cfg)
    write_cog(frac_p, b_frac, grid, ["building_fraction"], dtype="float32")
    write_cog(ohm_p, o_frac, grid, ["other_human_made_fraction"], dtype="float32")
    write_cog(lab_p, np.stack([train, score]), grid, ["label", "label_score"], nodata=cfg.classes.nodata,
              tags={"inputs_hash": fp, "osm_snapshot": cfg.osm.snapshot,
                    "classes": ",".join(f"{k}={v}" for k, v in cfg.classes.codes.items())})
    codes = cfg.classes.codes
    log.info("%s: %d footprints, %d infrastructure shapes; building %.2f%%, other_human_made %.2f%%, "
             "mixed (not trained on) %.2f%% of pixels", tile, len(geoms), len(o_geoms),
             100 * float((train == codes["building"]).mean()), 100 * float((train == codes["other_human_made"]).mean()),
             100 * float(((b_frac > 0) | (o_frac > 0))[train == cfg.classes.nodata].sum() / train.size))
    return frac_p, lab_p
