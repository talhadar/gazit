"""Stage-2 labels on a tile's 10 m grid from Overture: building footprint fraction, infrastructure mask,
and a 3-state label (building / other human-made / unlabelled).

Building fraction = share of each pixel covered by footprints, measured on a ``supersample`` x
``supersample`` sub-pixel grid (overlapping footprints are not double counted). Infrastructure =
buffered roads and rail plus selected land-use polygons.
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

from landcover.labels import Grid, _stored_hash, _write, tile_grid

from .builtup_config import BuiltupConfig, LabelRules
from .overture import fetch_tile, read_layer
from .paths import builtup_fraction_path, builtup_label_path

log = logging.getLogger("landcover_v2.builtup_labels")

BUILDING, OTHER, UNLABELLED = 1, 0, 255
BLOCK_ROWS = 256


def project(geoms: list, src_crs, dst_crs) -> list:
    """Reproject shapely geometries (cheap vectorised coordinate transform)."""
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
    left, bottom, right, top = grid.bounds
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


def infrastructure_shapes(seg_geoms: list, seg_attrs: dict, lu_geoms: list, lu_attrs: dict,
                          cfg: BuiltupConfig) -> tuple[list, list]:
    """(buffered road/rail polygons, land-use polygons) in the geoms' CRS (metres).

    Roads are buffered by half their configured full width; classes with width 0 or absent are skipped.
    """
    lines = []
    for g, sub, cls in zip(seg_geoms, seg_attrs["subtype"], seg_attrs["class"]):
        if sub == "rail":
            width = cfg.roads.rail_buffer_m
        elif sub == "road":
            width = cfg.roads.buffer_m.get(cls or "unknown", 0)
        else:
            continue
        if width > 0:
            lines.append((g, width / 2))
    roads = [g.buffer(r) for g, r in lines]
    keep = set(cfg.infrastructure.land_use_classes)
    land = [g for g, c in zip(lu_geoms, lu_attrs["class"]) if c in keep]
    return roads, land


def infrastructure_mask(roads: list, land: list, grid: Grid) -> np.ndarray:
    """bool (H, W). Buffered roads touch any pixel they cross (they are narrower than a pixel);
    land-use polygons need to cover the pixel centre."""
    mask = np.zeros(grid.shape, bool)
    kw = dict(out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8")
    if roads:
        mask |= rasterize([(g, 1) for g in roads], all_touched=True, **kw).astype(bool)
    if land:
        mask |= rasterize([(g, 1) for g in land], **kw).astype(bool)
    return mask


def three_state(fraction: np.ndarray, infra: np.ndarray, rules: LabelRules) -> np.ndarray:
    """1 building (fraction >= min), 0 other human-made (fraction < max and on infrastructure), else 255."""
    label = np.full(fraction.shape, UNLABELLED, np.uint8)
    label[infra & (fraction < rules.other_max_fraction)] = OTHER
    label[fraction >= rules.building_min_fraction] = BUILDING
    return label


def build_builtup_labels(tile: str, year: int, cfg: BuiltupConfig, grid: Grid | None = None,
                         force: bool = False) -> tuple:
    """Write the fraction and label rasters for a tile. Idempotent; rebuilt when the fingerprint
    (Overture release, buffers, classes, thresholds) changes or with ``force``."""
    frac_p, lab_p = builtup_fraction_path(tile, year), builtup_label_path(tile, year)
    fp = cfg.label_fingerprint()
    if not force and frac_p.exists() and lab_p.exists() and _stored_hash(lab_p) == fp:
        log.info("%s: built-up labels exist, skipping", tile)
        return frac_p, lab_p
    grid = grid or tile_grid(tile, year)
    bbox = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    paths = fetch_tile(cfg.overture.release, tile, bbox)

    b_geoms, _ = read_layer(paths["buildings"])
    fraction = footprint_fraction(project(b_geoms, "EPSG:4326", grid.crs), grid, cfg.labels.supersample)
    s_geoms, s_attrs = read_layer(paths["segments"])
    l_geoms, l_attrs = read_layer(paths["land_use"])
    roads, land = infrastructure_shapes(project(s_geoms, "EPSG:4326", grid.crs), s_attrs,
                                        project(l_geoms, "EPSG:4326", grid.crs), l_attrs, cfg)
    infra = infrastructure_mask(roads, land, grid)
    label = three_state(fraction, infra, cfg.labels)

    # the label raster is the "done" marker (it carries the fingerprint): written last
    _write(frac_p, fraction, grid, None, ["building_fraction"], dtype="float32")
    _write(lab_p, np.stack([label, infra.astype(np.uint8)]), grid, None,
           ["label", "infrastructure"], tags={"inputs_hash": fp, "overture_release": cfg.overture.release})
    n = label.size
    log.info("%s: %d footprints; building %.2f%%, other human-made %.2f%%, unlabelled %.2f%%", tile, len(b_geoms),
             100 * (label == BUILDING).sum() / n, 100 * (label == OTHER).sum() / n,
             100 * (label == UNLABELLED).sum() / n)
    return frac_p, lab_p


def preview_png(tile: str, year: int, month: int, out, window: tuple[int, int, int, int] | None = None) -> None:
    """Side-by-side PNG: composite RGB | footprint fraction | 3-state label (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.colors import ListedColormap
    from rasterio.windows import Window

    from landcover.paths import composite_path

    win = Window(*window) if window else None
    with composite_path(tile, year, month).read() as cpl, rasterio.open(cpl) as ds:
        rgb = ds.read([3, 2, 1], window=win).astype(np.float32)
    rgb = np.clip(np.moveaxis(rgb, 0, -1) / 3000, 0, 1) ** 0.8
    with builtup_fraction_path(tile, year).read() as fpl, rasterio.open(fpl) as ds:
        frac = ds.read(1, window=win)
    with builtup_label_path(tile, year).read() as lpl, rasterio.open(lpl) as ds:
        lab = ds.read(1, window=win)
    shown = np.select([lab == BUILDING, lab == OTHER], [2, 1], 0)  # 0 unlabelled, 1 other, 2 building
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5), sharex=True, sharey=True)
    ax[0].imshow(rgb); ax[0].set_title(f"{tile} {year}{month:02d} composite")
    im = ax[1].imshow(frac, cmap="magma", vmin=0, vmax=1); ax[1].set_title("building footprint fraction")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    ax[2].imshow(shown, cmap=ListedColormap(["#dddddd", "#2a6fdb", "#e8412c"]), vmin=0, vmax=2, interpolation="nearest")
    ax[2].set_title("label: red building, blue other human-made, grey unlabelled")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
