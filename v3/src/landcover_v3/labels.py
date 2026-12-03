"""Label rasters from OSM (+ monthly SCL for water): water, agricultural, building, other_human_made and other.

Static per tile (OSM only, fingerprinted): ``building_fraction``, ``other_human_made_fraction``, ``agricultural_fraction`` and
``osm_water_fraction`` (inland water polygons plus sea = outside the land polygons). Per tile-month the label
raster combines them with that month's SCL water share (``water.py`` sidecar): water = OSM water AND SCL share >=
``scl_water_min``; not-water (free to carry the other classes) = not OSM water AND share <= ``scl_not_water_max``.
Anything else (sources disagree, share in between, no valid observation) is ``nodata`` in both bands. Water comes
first in the overlap order, agricultural last. Water is a label only; nothing here is applied at prediction time.

Covered shares (on a ``supersample`` x ``supersample`` sub-pixel grid, overlaps counted once) are stored as
``building_fraction`` and ``other_human_made_fraction``. The label raster has two uint8 bands:
``label`` (training) and ``label_score`` (scoring). Precedence: building > other_human_made > agricultural, each
needing its share (agricultural: the farmland share left after the other two) >= its threshold, so roads and buildings
inside farmland keep their own class. A pixel with some built cover but none qualifying is *mixed*: ``nodata`` in the
training band, and in the scoring band whichever of building / other_human_made / agricultural / uncovered holds most of it
(where uncovered wins: ``other``, unless the check below removes it). The label raster carries the
fingerprint (month fingerprint: static one + that month's sidecar) and is written last.

``other`` (code 4): dry pixels with no OSM cover at all (no building, infrastructure or farmland share), where neither
WorldCover 2021 nor Esri 2021 says cropland or built-up (``checks.py``; the codes are ``labels.other_check``). The two maps
only remove pixels from ``other``: they never create code 0-3, and a pixel they remove stays ``nodata`` (not trained on).
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from shapely import STRtree

from .checks import check_masks, read_check_codes
from .config import Config
from .land import land_polygons, sea_geoms
from .osm import fetch_agricultural, fetch_buildings, fetch_other_human_made, fetch_water
from .paths import (agricultural_fraction_path, building_fraction_path, label_path, osm_water_fraction_path, other_check_path,
                    other_human_made_fraction_path, water_share_path)
from .raster import Grid, project, stored_hash, tile_grid, write_cog

log = logging.getLogger("landcover_v3.labels")

BLOCK_ROWS = 256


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


def agricultural_geoms(feats: list[dict], cfg: Config, crs) -> list:
    """Farmland polygons projected to ``crs``. Only polygons whose ``landuse`` is in the configured list count, whatever
    else the answer holds (meadow, grass and farmyard never produce agricultural)."""
    wanted = set(cfg.osm.agricultural.landuse)
    keep = [shapely.geometry.shape(f["geometry"]) for f in feats
            if f.get("geometry") and f["geometry"].get("type") in ("Polygon", "MultiPolygon")
            and (f.get("properties") or {}).get("landuse") in wanted]
    return project(keep, "EPSG:4326", crs)


def compose_labels(building_frac: np.ndarray, ohm_frac: np.ndarray, agri_frac: np.ndarray,
                   cfg: Config, vetoed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(train, score) uint8 label bands from the three cover shares; see the module docstring.
    ``vetoed``: bool, True where WorldCover or Esri says cropland / built-up (no ``other`` there); None: nowhere."""
    c, nd = cfg.classes.codes, cfg.classes.nodata
    b = building_frac
    o = np.minimum(ohm_frac, 1 - b)  # infrastructure under a building counts once, for the building
    is_b = b >= cfg.labels.building_min_fraction
    is_o = ~is_b & (o >= cfg.labels.other_human_made_min_fraction)
    a = np.minimum(agri_frac, np.clip(1 - b - o, 0, 1))  # farmland under a road or building counts once, for that
    is_a = ~is_b & ~is_o & (a >= cfg.labels.agricultural_min_fraction)
    train = np.full(building_frac.shape, nd, np.uint8)
    train[is_b] = c["building"]
    train[is_o] = c["other_human_made"]
    train[is_a] = c["agricultural"]
    rest = np.clip(1 - b - o - a, 0, 1)
    veto = np.zeros(b.shape, bool) if vetoed is None else vetoed
    bare = (b <= 0) & (o <= 0) & (agri_frac <= 0)   # no OSM positive tag touches the pixel
    train[bare & ~veto] = c["other"]
    mixed = ~is_b & ~is_o & ~is_a & ~bare
    top = np.maximum(np.maximum(b, o), a)
    score = train.copy()
    win = mixed & (top > rest)
    score[win & (b == top)] = c["building"]
    score[win & (b < top) & (o == top)] = c["other_human_made"]
    score[win & (b < top) & (o < top)] = c["agricultural"]
    score[mixed & ~win & ~veto] = c["other"]     # the uncovered part holds most of the pixel
    return train, score


def water_masks(osm_water_frac: np.ndarray, scl_share: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """(is_water, is_not_water) for one month. Pixels in neither are left out of training: OSM and SCL disagree, SCL
    lies between the two thresholds, or SCL has no valid observation (NaN)."""
    r = cfg.labels
    osm_water = osm_water_frac >= r.water_min_fraction
    known = np.isfinite(scl_share)
    with np.errstate(invalid="ignore"):
        is_water = osm_water & known & (scl_share >= r.scl_water_min)
        is_dry = ~osm_water & known & (scl_share <= r.scl_not_water_max)
    return is_water, is_dry


def compose_month(building_frac: np.ndarray, ohm_frac: np.ndarray, agri_frac: np.ndarray, osm_water_frac: np.ndarray,
                  scl_share: np.ndarray, cfg: Config, vetoed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(train, score) bands of one tile-month. Overlap order: water, building, other_human_made, then agricultural;
    ``other`` is what no OSM tag covers and the WorldCover / Esri check (``vetoed``) leaves."""
    train, score = compose_labels(building_frac, ohm_frac, agri_frac, cfg, vetoed)
    is_water, is_dry = water_masks(osm_water_frac, scl_share, cfg)
    undecided = ~(is_water | is_dry)
    for band in (train, score):
        band[undecided] = cfg.classes.nodata
        band[is_water] = cfg.classes.codes["water"]
    return train, score


def static_fingerprint(cfg: Config) -> str:
    """Label fingerprint plus the extent of the land mask (sea comes from it): a rebuilt mask rebuilds the fractions."""
    from landcover.paths import land_mask_extent_path
    ext = land_mask_extent_path()
    box = ext.read_json()["bbox"] if ext.exists() else None
    return hashlib.sha256(f"{cfg.label_fingerprint()}:{box}".encode()).hexdigest()[:16]


def month_fingerprint(static_fp: str, sidecar_hash: str | None) -> str:
    """A month's labels depend on the static fingerprint and on that month's SCL sidecar (its scenes and settings)."""
    return hashlib.sha256(f"{static_fp}:{sidecar_hash}".encode()).hexdigest()[:16]


def _read(ref, grid: Grid | None = None) -> np.ndarray:
    import rasterio
    with ref.read() as p, rasterio.open(p) as ds:
        if grid is not None and (ds.shape != grid.shape or ds.transform != grid.transform):
            raise ValueError(f"{ref} is not on the tile grid")
        return ds.read(1)


def build_fractions(tile: str, cfg: Config, grid: Grid, force: bool = False, session=None, check_reader=None) -> bool:
    """Write the four OSM fraction rasters and the WorldCover/Esri check raster unless they are current. True when (re)built.
    Raises OsmError / FileNotFoundError (land mask) before writing anything."""
    year = cfg.year
    bld_p, ohm_p, wat_p, agr_p = (building_fraction_path(tile, year), other_human_made_fraction_path(tile, year),
                                  osm_water_fraction_path(tile, year), agricultural_fraction_path(tile, year))
    chk_p = other_check_path(tile, year)
    paths = (bld_p, ohm_p, wat_p, agr_p, chk_p)
    fp = static_fingerprint(cfg)
    if not force and all(p.exists() for p in paths) and all(stored_hash(p) == fp for p in paths):
        log.info("%s: OSM fractions exist (fingerprint %s), skipping", tile, fp)
        return False
    bbox = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    feats = fetch_buildings(cfg, tile, bbox, session=session)
    osm = fetch_other_human_made(cfg, tile, bbox, session=session)
    inland = fetch_water(cfg, tile, bbox, session=session)
    farm = fetch_agricultural(cfg, tile, bbox, session=session)
    land = land_polygons(bbox)
    codes = (check_reader or read_check_codes)(tile, grid, cfg)
    for name, arr in codes.items():
        if not arr.any():
            log.warning("%s: %s has no data over the tile; it removes nothing from 'other'", tile, name)
    geoms = [shapely.geometry.shape(f["geometry"]) for f in feats if f.get("geometry")]
    b_frac = footprint_fraction(project(geoms, "EPSG:4326", grid.crs), grid, cfg.labels.supersample)
    o_geoms = other_human_made_geoms(osm, cfg, grid.crs)
    o_frac = footprint_fraction(o_geoms, grid, cfg.labels.supersample)
    a_geoms = agricultural_geoms(farm, cfg, grid.crs)
    a_frac = footprint_fraction(a_geoms, grid, cfg.labels.supersample)
    lakes = [shapely.geometry.shape(f["geometry"]) for f in inland
             if f.get("geometry") and f["geometry"].get("type") in ("Polygon", "MultiPolygon")]
    sea = sea_geoms(land, grid)
    w_frac = footprint_fraction(project(lakes, "EPSG:4326", grid.crs) + sea, grid, cfg.labels.supersample)
    tags = {"inputs_hash": fp, "osm_snapshot": cfg.osm.snapshot}
    chk = check_masks(codes, cfg)
    write_cog(chk_p, chk, grid, ["worldcover_check", "esri_check"], tags=tags)
    write_cog(wat_p, w_frac, grid, ["osm_water_fraction"], dtype="float32", tags=tags)
    write_cog(agr_p, a_frac, grid, ["agricultural_fraction"], dtype="float32", tags=tags)
    write_cog(ohm_p, o_frac, grid, ["other_human_made_fraction"], dtype="float32", tags=tags)
    write_cog(bld_p, b_frac, grid, ["building_fraction"], dtype="float32", tags=tags)  # written last
    log.info("%s: %d footprints, %d infrastructure shapes, %d inland water polygons, %d farmland polygons, %d land polygons; OSM water %.2f%% "
             "of pixels (sea %s)", tile, len(geoms), len(o_geoms), len(lakes), len(a_geoms), len(land),
             100 * float((w_frac >= cfg.labels.water_min_fraction).mean()), "yes" if sea else "no")
    return True


def build_labels(tile: str, cfg: Config, months: list[int] | None = None, grid: Grid | None = None,
                 force: bool = False, session=None, check_reader=None) -> dict[int, str]:
    """Write the fraction rasters, then one label raster per tile-month; returns {month: status}.

    Status: "built", "skipped" (fingerprint of the OSM inputs and the month's SCL sidecar unchanged) or "no_sidecar"
    (the SCL water share of that month is missing: run the ``water`` command; nothing is written for it).
    """
    year = cfg.year
    grid = grid or tile_grid(tile, year)
    rebuilt = build_fractions(tile, cfg, grid, force, session, check_reader)
    fp = static_fingerprint(cfg)
    fracs = None
    status: dict[int, str] = {}
    for m in months or range(1, 13):
        sc = water_share_path(tile, year, m)
        if not sc.exists():
            log.warning("%s %d-%02d: no SCL water-share sidecar, month skipped", tile, year, m)
            status[m] = "no_sidecar"
            continue
        mfp = month_fingerprint(fp, stored_hash(sc))
        out = label_path(tile, year, m)
        if not force and not rebuilt and out.exists() and stored_hash(out) == mfp:
            status[m] = "skipped"
            continue
        if fracs is None:
            fracs = (_read(building_fraction_path(tile, year)), _read(other_human_made_fraction_path(tile, year)),
                     _read(agricultural_fraction_path(tile, year)), _read(osm_water_fraction_path(tile, year)))
            with other_check_path(tile, year).read() as p, rasterio.open(p) as ds:
                veto = ds.read().any(axis=0)
        scl = _read(sc, grid)
        train, score = compose_month(*fracs, scl, cfg, veto)
        write_cog(out, np.stack([train, score]), grid, ["label", "label_score"], nodata=cfg.classes.nodata,
                  tags={"inputs_hash": mfp, "osm_snapshot": cfg.osm.snapshot,
                        "classes": ",".join(f"{k}={v}" for k, v in cfg.classes.codes.items())})
        c = cfg.classes.codes
        log.info("%s %d-%02d: water %.2f%%, agricultural %.2f%%, building %.2f%%, other_human_made %.2f%%, other %.2f%%, "
                 "not trained on %.2f%% of pixels",
                 tile, year, m, *(100 * float((train == c[k]).mean()) for k in ("water", "agricultural", "building", "other_human_made", "other")),
                 100 * float((train == cfg.classes.nodata).mean()))
        status[m] = "built"
    return status
