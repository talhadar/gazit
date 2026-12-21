"""Merge cached tile composites of one month into a single polygon-cropped, composite-compatible image.

The output is a 7-band image (five reflectance bands, acquisition day, quality) in the UTM zone of the
polygon centroid at 10 m. Per pixel the best tile wins (clean > fallback > nodata; ties go to a tile in the
target zone, then to the first tile alphabetically) and all bands come from that one tile. Tiles in the target
zone are copied without resampling; tiles from other zones are warped onto the target grid (bilinear for
reflectance, nearest for day and quality). Pixels outside the polygon are masked (reflectance and day 0, quality 2).
Composites on S3 are read in place for areas up to ``IN_PLACE_MAX_PX`` (only the tiles' area is fetched), unless an
up-to-date copy is already cached; larger areas download whole composites into the cache.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.errors import RasterioIOError
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry.base import BaseGeometry
import shapely

from .aoi import GridTile, RESOLUTION_M, target_epsg
from .composite_core import QUALITY_CLEAN, QUALITY_FALLBACK, QUALITY_NODATA
from .composite_io import BAND_NAMES, _write_cog
from .paths import composite_path, composite_stats_path
from .storage import as_ref
from .storage.remote import window_sources

log = logging.getLogger("landcover.mosaic")

N_BANDS = len(BAND_NAMES)
_UNCOVERED = QUALITY_NODATA + 1  # sentinel: no tile covers the pixel (ends up as nodata)
_ALIGN_TOL = 1e-6
# Up to this many target pixels (40 x 40 km at 10 m) composites on S3 are read in place, fetching only the area;
# larger areas download whole composites, which is faster once most of a tile is needed.
IN_PLACE_MAX_PX = 4000 * 4000


class MosaicError(ValueError):
    """The mosaic cannot be built."""


@dataclass
class MosaicResult:
    image: Path
    stats_path: Path
    stats: dict
    missing_tiles: list[str] = field(default_factory=list)


def mosaic_name(name: str, year: int, month: int) -> str:
    return f"{name}_{year}{month:02d}.tif"


def project_geometry(geom: BaseGeometry, src_epsg: int, dst_epsg: int) -> BaseGeometry:
    t = Transformer.from_crs(f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True)

    def fwd(xy):
        x, y = t.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])

    return shapely.transform(geom, fwd)


def target_grid(poly_utm: BaseGeometry, buffer_px: int = 0, res: float = RESOLUTION_M) -> tuple[Affine, int, int]:
    """(transform, height, width) of the 10 m grid (aligned to multiples of 10 m, like the tile grids) covering the polygon plus a pixel buffer."""
    pad = buffer_px * res
    minx, miny, maxx, maxy = poly_utm.bounds
    left = math.floor((minx - pad) / res) * res
    right = math.ceil((maxx + pad) / res) * res
    bottom = math.floor((miny - pad) / res) * res
    top = math.ceil((maxy + pad) / res) * res
    return Affine(res, 0, left, 0, -res, top), int(round((top - bottom) / res)), int(round((right - left) / res))


def polygon_mask(poly_utm: BaseGeometry, transform: Affine, height: int, width: int) -> np.ndarray:
    """True inside the polygon."""
    return rasterize([(poly_utm, 1)], out_shape=(height, width), transform=transform, fill=0,
                     all_touched=False, dtype="uint8").astype(bool)


def _place(ds, transform: Affine, height: int, width: int) -> tuple[slice, slice, slice, slice] | None:
    """Output and source slices (rows, cols, rows, cols) where the tile overlaps the target grid.
    Raises if the tile is not on the target's 10 m grid (that would need resampling)."""
    t = ds.transform
    if not (abs(t.a - transform.a) < _ALIGN_TOL and abs(t.e - transform.e) < _ALIGN_TOL
            and abs(t.b) < _ALIGN_TOL and abs(t.d) < _ALIGN_TOL):
        raise MosaicError(f"{ds.name}: pixel size/orientation differs from the target grid")
    dx, dy = (t.c - transform.c) / transform.a, (t.f - transform.f) / transform.e
    if abs(dx - round(dx)) > _ALIGN_TOL or abs(dy - round(dy)) > _ALIGN_TOL:
        raise MosaicError(f"{ds.name}: not aligned to the target 10 m grid")
    c0, r0 = int(round(dx)), int(round(dy))  # tile origin in output pixels
    oc0, or0 = max(c0, 0), max(r0, 0)
    oc1, or1 = min(c0 + ds.width, width), min(r0 + ds.height, height)
    if oc1 <= oc0 or or1 <= or0:
        return None
    return (slice(or0, or1), slice(oc0, oc1), slice(or0 - r0, or1 - r0), slice(oc0 - c0, oc1 - c0))


def _warp_tile(ds, target: int, transform: Affine, height: int, width: int) -> np.ndarray | None:
    """Resample a tile from another UTM zone onto the target grid (``None`` if it does not reach it).

    Reflectance is bilinear; acquisition day and quality are nearest so they stay valid categorical values.
    Target pixels the tile does not cover get quality ``_UNCOVERED`` (they lose to every real pixel)."""
    dst_crs = rasterio.crs.CRS.from_epsg(target)
    left, top = transform.c, transform.f
    right, bottom = left + width * transform.a, top + height * transform.e
    sl, sb, sr, st = transform_bounds(dst_crs, ds.crs, left, bottom, right, top, densify_pts=21)
    pad = 2 * ds.res[0]  # a couple of source pixels so bilinear has its neighbours at the window edge
    win = from_bounds(sl - pad, sb - pad, sr + pad, st + pad, ds.transform)
    if not _overlaps(win, ds):
        return None
    c0, r0 = max(math.floor(win.col_off), 0), max(math.floor(win.row_off), 0)
    c1, r1 = min(math.ceil(win.col_off + win.width), ds.width), min(math.ceil(win.row_off + win.height), ds.height)
    if c1 <= c0 or r1 <= r0:
        return None
    win = Window(c0, r0, c1 - c0, r1 - r0)
    src = ds.read(window=win)
    src_tr = ds.window_transform(win)
    out = np.zeros((N_BANDS, height, width), dtype=np.int16)
    out[-1] = _UNCOVERED
    kw = dict(src_transform=src_tr, src_crs=ds.crs, dst_transform=transform, dst_crs=dst_crs)
    for b in range(5):
        # Pixels outside the tile stay 0 here; their quality marks them uncovered.
        reproject(src[b], out[b], resampling=Resampling.bilinear, **kw)
    for b in (5, 6):
        reproject(src[b], out[b], resampling=Resampling.nearest, dst_nodata=_UNCOVERED if b == 6 else None, **kw)
    if not np.any(out[-1] != _UNCOVERED):
        return None
    return out


def _overlaps(win: Window, ds) -> bool:
    return win.col_off < ds.width and win.row_off < ds.height and win.col_off + win.width > 0 \
        and win.row_off + win.height > 0


def merge_tiles(sources: list[tuple[str, "Path | str"]], target: int, transform: Affine, height: int, width: int
                ) -> tuple[np.ndarray, dict[str, int]]:
    """Per-pixel best-tile merge. ``sources`` are (tile name, composite path or GDAL ``/vsis3/`` path); returns the
    (7, H, W) int16 stack and the number of pixels won by each tile. Tiles in the target zone take part first."""
    stack = np.zeros((N_BANDS, height, width), dtype=np.int16)
    best = np.full((height, width), _UNCOVERED, dtype=np.uint8)
    won: dict[str, int] = {}
    ordered = []
    for name, path in sources:
        with rasterio.open(path) as ds:
            if ds.count != N_BANDS:
                raise MosaicError(f"{path}: expected {N_BANDS} bands, found {ds.count}")
            epsg = ds.crs.to_epsg() if ds.crs else None
        ordered.append((epsg != target, name, path, epsg))
    for _, name, path, epsg in sorted(ordered):
        with rasterio.open(path) as ds:
            won[name] = 0
            if epsg == target:
                place = _place(ds, transform, height, width)
                if place is None:
                    continue
                orows, ocols, srows, scols = place
                data = ds.read(window=((srows.start, srows.stop), (scols.start, scols.stop)))
            else:
                if epsg is None:
                    raise MosaicError(f"{name}: tile has no EPSG code")
                data = _warp_tile(ds, target, transform, height, width)
                if data is None:
                    continue
                orows, ocols = slice(0, height), slice(0, width)
        q = data[-1].astype(np.uint8)
        take = q < best[orows, ocols]  # strict: earlier (higher-priority) tiles keep ties
        view = stack[:, orows, ocols]
        view[:, take] = data[:, take]
        best[orows, ocols] = np.where(take, q, best[orows, ocols])
        won[name] = int(take.sum())
    stack[-1][best == _UNCOVERED] = QUALITY_NODATA
    return stack, won


def quality_stats(quality: np.ndarray, inside: np.ndarray) -> dict:
    """Clean/fallback/nodata percentages over the pixels inside the polygon only."""
    n = int(inside.sum())
    if n == 0:
        raise MosaicError("the polygon covers no pixel of the 10 m grid")
    q = quality[inside]
    return {"pixels_in_polygon": n,
            "pct_clean": round(100 * float((q == QUALITY_CLEAN).sum()) / n, 3),
            "pct_fallback": round(100 * float((q == QUALITY_FALLBACK).sum()) / n, 3),
            "pct_nodata": round(100 * float((q == QUALITY_NODATA).sum()) / n, 3)}


def _tile_scene_info(tile: str, year: int, month: int) -> dict:
    p = as_ref(composite_stats_path(tile, year, month))
    if not p.exists():
        return {}
    st = p.read_json()
    return {k: st[k] for k in ("scenes_available", "scenes_used", "used_products") if k in st}


def mosaic_month(aoi: BaseGeometry, tiles: list[GridTile], year: int, month: int, out_path: Path, *,
                 mask: bool = True, buffer_px: int = 0, composite_for=composite_path) -> MosaicResult:
    """Merge the cached composites of ``tiles`` for one month into ``out_path`` (+ ``.stats.json``).

    ``aoi`` is the WGS84 polygon. Tiles without a cached composite are skipped and reported in
    ``missing_tiles``; it is an error if none exists. ``mask=False`` keeps the imagery outside the polygon.
    """
    target = target_epsg(aoi)
    poly = project_geometry(aoi, 4326, target)
    transform, height, width = target_grid(poly, buffer_px)
    present, missing = [], []
    for t in sorted(tiles, key=lambda t: t.name):
        p = as_ref(composite_for(t.name, year, month))
        (present if p.exists() else missing).append((t.name, p))
    if not present:
        raise MosaicError(f"no cached composite for {year}-{month:02d} in tiles "
                          f"{', '.join(n for n, _ in missing) or '(none selected)'}")
    for name, _ in missing:
        log.warning("%s %d-%02d: composite not cached, skipped", name, year, month)

    names, refs = [n for n, _ in present], [r for _, r in present]
    in_place = height * width <= IN_PLACE_MAX_PX
    t0 = time.monotonic()
    try:
        with window_sources(refs, in_place) as srcs:
            stack, won = merge_tiles(list(zip(names, srcs)), target, transform, height, width)
            n_remote = sum(isinstance(s, str) for s in srcs)
    except RasterioIOError as e:
        if not in_place:
            raise
        log.warning("reading the area from S3 in place failed (%s); downloading the whole composites", e)
        with window_sources(refs, False) as srcs:
            stack, won = merge_tiles(list(zip(names, srcs)), target, transform, height, width)
        n_remote = 0
    if n_remote:
        log.info("%s: read %d x %d px from %d composite(s) on S3 in %.1f s", Path(out_path).name, width, height,
                 n_remote, time.monotonic() - t0)
    inside = polygon_mask(poly, transform, height, width)
    # With a buffer, the margin around the polygon is real imagery; stats still count the polygon only.
    stats = quality_stats(stack[-1], inside)
    if mask:
        stack[:, ~inside] = 0
        stack[-1][~inside] = QUALITY_NODATA

    stats.update(
        year=year, month=month, epsg=target, resolution_m=RESOLUTION_M, width=width, height=height,
        buffer_px=buffer_px, masked=mask,
        tiles={n: {"pixels_won": won.get(n, 0), **_tile_scene_info(n, year, month)} for n, _ in present},
        missing_tiles=[n for n, _ in missing],
        needs_attention=(stats["pct_fallback"] + stats["pct_nodata"]) > 20.0)
    out_path = Path(out_path)
    _write_cog(out_path, stack, transform, rasterio.crs.CRS.from_epsg(target))
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=1))
    log.info("%s: %d tile(s), clean %.1f%% fallback %.1f%% nodata %.1f%% inside the polygon",
             out_path.name, len(present), stats["pct_clean"], stats["pct_fallback"], stats["pct_nodata"])
    return MosaicResult(out_path, stats_path, stats, [n for n, _ in missing])


def download_missing(plan: dict, cfg, profile: str | None = None, runner=None) -> int:
    """Run the composite step for tile-months of the plan that are not cached yet; returns how many
    tile-months were requested. ``runner(tiles, year, months, profile)`` defaults to the real composite
    command and is injectable for tests."""
    todo: dict[tuple[str, int], list[int]] = {}
    for c in plan["composites"]:
        if c["status"] == "to_download":
            todo.setdefault((c["tile"], c["year"]), []).append(c["month"])
    if runner is None:
        runner = _default_runner(cfg)
    n = 0
    for (tile, year), months in sorted(todo.items()):
        runner([tile], year, sorted(months), profile)
        n += len(months)
    return n


def _default_runner(cfg):
    def run(tiles, year, months, profile):
        from .composite_run import run_composites
        from .credentials import load_credentials
        from .s3fetch import S3Fetcher
        from .search import get_scene_table
        fetcher = S3Fetcher(load_credentials(profile))
        run_composites(tiles, year, lambda t: get_scene_table(t, year), fetcher, cfg, months=months)
    return run
