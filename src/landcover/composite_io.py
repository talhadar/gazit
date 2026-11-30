"""I/O wrapper around the pure compositing core: lazy download, BOA offset,
resampling, COG writing and per-composite stats."""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window as RioWindow, transform as window_transform

from .composite_core import (QUALITY_CLEAN, QUALITY_FALLBACK, QUALITY_NODATA, Acquisition,
                             CompositeParams, composite_month)
from .config import Config
from .paths import Window, composite_path, composite_stats_path, raw_dir
from .s3fetch import Fetcher
from .search import Scene
from .storage import Ref, as_ref

log = logging.getLogger("landcover.composite")

BANDS = ["B02", "B03", "B04", "B08", "B11"]
BAND_NAMES = BANDS + ["src_day", "quality"]
BOA_OFFSET = 1000
OFFSET_FROM_BASELINE = 4.0


def delete_month_composites(tiles: list[str], year: int, month: int) -> list[tuple[Ref, int]]:
    """Free the disk of a month's full-tile composites: for every tile delete the composite and each sibling
    sharing its stem (render PNGs, ``.aux.xml``...), except the small ``.stats.json``. Missing files are ignored.
    Only composites on local storage are deleted (shared object storage is left alone).
    Returns ``(ref, size in bytes)`` of everything deleted."""
    deleted: list[tuple[Ref, int]] = []
    for tile in tiles:
        tif = composite_path(tile, year, month)
        if tif.local_path() is None:
            continue
        keep = composite_stats_path(tile, year, month)
        stem = tif.name[: -len(tif.suffix)]
        for f in sorted(tif.parent.list(delimiter=True).objects, key=lambda r: r.key):
            if f.key == keep.key or not f.name.startswith(stem + "."):
                continue
            info = f.stat()
            if info is None:
                continue
            f.delete()
            deleted.append((f, info.size))
    return deleted


def boa_offset(processing_baseline: str) -> int:
    """Offset to subtract from raw DN: 1000 for processing baseline >= 04.00, else 0."""
    return BOA_OFFSET if float(processing_baseline) >= OFFSET_FROM_BASELINE else 0


def params_from_config(cfg: Config) -> CompositeParams:
    c = cfg.compositing
    return CompositeParams(scl_bad=frozenset(c.scl_bad), dilate_classes=frozenset(c.dilate_classes),
                           dilation_px=c.dilation_px_20m)


def scenes_for_month(scenes: list[Scene], year: int, month: int) -> list[Scene]:
    prefix = f"{year}-{month:02d}-"
    return sorted((s for s in scenes if s.datetime.startswith(prefix)),
                  key=lambda s: (s.datetime, s.product_id))


def _read_scl(path: Path) -> tuple[np.ndarray, Affine, object]:
    with rasterio.open(path) as ds:
        return ds.read(1), ds.transform, ds.crs


def _read_bands(fetcher: Fetcher, scene: Scene, shape: tuple[int, int],
                on_bytes: Callable[[int], None] = lambda n: None) -> np.ndarray:
    """(5, H, W) int16 at 10 m. B11 bilinear-upsampled; BOA offset applied; clipped at 0."""
    off = boa_offset(scene.processing_baseline)
    out = np.zeros((len(BANDS), *shape), dtype=np.int16)
    for i, band in enumerate(BANDS):
        path, nbytes = fetcher.fetch(scene.product_id, band, scene.assets[band])
        on_bytes(nbytes)
        with rasterio.open(path) as ds:
            kw = {} if ds.shape == shape else {"out_shape": shape, "resampling": Resampling.bilinear}
            dn = ds.read(1, **kw).astype(np.int32)
        valid = dn > 0  # raw 0 is nodata; keep it 0 after the offset
        out[i] = np.where(valid, np.clip(dn - off, 0, np.iinfo(np.int16).max), 0)
    return out


def _write_cog(out: "Ref | Path", stack: np.ndarray, transform: Affine, crs, names: list[str] | None = BAND_NAMES) -> None:
    profile = dict(driver="COG", dtype="int16", count=stack.shape[0], height=stack.shape[1],
                   width=stack.shape[2], crs=crs, transform=transform, compress="DEFLATE",
                   predictor=2, blocksize=512, overview_resampling="nearest")
    with as_ref(out).write() as tmp:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(stack)
            for i, name in enumerate(names or [], 1):
                dst.set_band_description(i, name)


def composite_stats(result, n_scenes: int, scene_ids: list[str]) -> dict:
    q = result.quality
    n = q.size
    return {"scenes_available": n_scenes, "scenes_used": len(result.scenes_used),
            "used_products": [scene_ids[i] for i in result.scenes_used],
            "pct_clean": round(100 * float((q == QUALITY_CLEAN).sum()) / n, 3),
            "pct_fallback": round(100 * float((q == QUALITY_FALLBACK).sum()) / n, 3),
            "pct_nodata": round(100 * float((q == QUALITY_NODATA).sum()) / n, 3)}


def clip_window(window: Window, shape: tuple[int, int]) -> Window:
    """Clip (col, row, w, h) to an image of ``shape`` (H, W); error if nothing remains."""
    c, r, w, h = window
    c0, r0 = max(c, 0), max(r, 0)
    c1, r1 = min(c + w, shape[1]), min(r + h, shape[0])
    if w <= 0 or h <= 0 or c1 <= c0 or r1 <= r0:
        raise ValueError(f"window {tuple(window)} does not intersect the {shape[1]}x{shape[0]} tile")
    return (c0, r0, c1 - c0, r1 - r0)


def cleanup_raw(scenes: list[Scene]) -> int:
    """Delete cached raw band files of these scenes (a product belongs to exactly one month).
    Returns bytes freed."""
    freed = 0
    for s in scenes:
        d = raw_dir() / s.product_id
        if d.is_dir():
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d)
    return freed


def _discard_cached(path: Path) -> None:
    """Delete a fetched file, but only if it lives in the raw cache (never a foreign source file)."""
    try:
        if path.is_file() and path.resolve().is_relative_to(raw_dir().resolve()):
            path.unlink()
    except OSError as e:
        log.warning("could not delete %s: %s", path, e)


def build_month(tile: str, year: int, month: int, scenes: list[Scene], fetcher: Fetcher,
                cfg: Config, keep_raw: bool = False, window: Window | None = None,
                plain_name: bool = False) -> Ref | None:
    """Build one tile-month composite. Idempotent: returns the existing file if present.
    With ``window`` (col, row, w, h in 10 m pixels) planning is scoped to the window, so only
    acquisitions needed to cover it are band-fetched, and only the window is written (to a
    separate ``_win...`` file).
    Streaming: SCLs are deleted once read and each contributing product's raw directory is
    deleted right after it is applied; on a rerun of an existing composite leftovers from a
    crash are cleared too. ``keep_raw`` disables all deletion."""
    out = composite_path(tile, year, month, window, plain_name)
    month_scenes = scenes_for_month(scenes, year, month)
    if out.exists():
        log.info("%s %d-%02d: composite exists, skipping", tile, year, month)
        if not keep_raw:
            cleanup_raw(month_scenes)
        return out
    if not month_scenes:
        log.warning("%s %d-%02d: no scenes in catalogue", tile, year, month)
        return None

    # SCL first, for every scene of the month; held in memory, file deleted once read.
    transferred = 0
    bands_loaded = 0

    def add_bytes(n: int) -> None:
        nonlocal transferred
        transferred += n

    def load_bands(s: Scene, shape: tuple[int, int]) -> np.ndarray:
        nonlocal bands_loaded
        bands_loaded += 1
        return _read_bands(fetcher, s, shape, add_bytes)

    scl_data = []
    for s in month_scenes:
        scl_path, nbytes = fetcher.fetch(s.product_id, "SCL", s.assets["SCL"])
        add_bytes(nbytes)
        scl_data.append(_read_scl(scl_path))
        if not keep_raw:
            _discard_cached(scl_path)
    h20, w20 = scl_data[0][0].shape
    transform20, crs = scl_data[0][1], scl_data[0][2]
    shape = (h20 * 2, w20 * 2)
    transform10 = transform20 @ Affine.scale(0.5)

    acqs = [Acquisition(day=int(s.datetime[8:10]), scl=scl,
                        load_bands=(lambda s=s: load_bands(s, shape)))
            for s, (scl, _, _) in zip(month_scenes, scl_data)]
    if window is not None:
        window = clip_window(window, shape)
        transform10 = window_transform(RioWindow(*window), transform10)
    # Plan from SCLs alone, then stream: fetch bands per needed acquisition and delete its
    # raw files right after it is applied. Non-contributing scenes never get band-fetched.
    on_done = None if keep_raw else (lambda i: cleanup_raw([month_scenes[i]]))
    result = composite_month(acqs, params_from_config(cfg), shape_10m=shape, on_done=on_done,
                             crop=window)

    stats = composite_stats(result, len(month_scenes), [s.product_id for s in month_scenes])
    stats.update(scenes_downloaded=bands_loaded, scenes_skipped=len(month_scenes) - bands_loaded,
                 mb_downloaded=round(transferred / 1e6, 3))
    # the composite itself is the "done" marker, so it is written last (stats first)
    composite_stats_path(tile, year, month, window, plain_name).write_json(stats, indent=1)
    _write_cog(out, result.stack(), transform10, crs)
    if not keep_raw:
        freed = cleanup_raw(month_scenes)
        log.info("%s %d-%02d: raw cache cleared (%.0f MB)", tile, year, month, freed / 1e6)
    log.info("%s %d-%02d: %d/%d scenes used, %d skipped (SCL only), %.0f MB downloaded, "
             "clean %.1f%% fallback %.1f%% nodata %.1f%%",
             tile, year, month, stats["scenes_used"], stats["scenes_available"],
             stats["scenes_skipped"], stats["mb_downloaded"], stats["pct_clean"], stats["pct_fallback"], stats["pct_nodata"])
    return out
