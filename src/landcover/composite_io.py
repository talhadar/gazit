"""I/O wrapper around the pure compositing core: lazy download, BOA offset,
resampling, COG writing and per-composite stats."""
from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window as RioWindow, transform as window_transform

from .composite_core import (QUALITY_CLEAN, QUALITY_FALLBACK, QUALITY_NODATA, Acquisition,
                             CompositeParams, apply_plan, plan_composite)
from .config import Config
from .paths import Window, composite_path, composite_stats_path, raw_dir
from .s3fetch import Fetched, Fetcher
from .search import Scene
from .storage import Ref, as_ref

log = logging.getLogger("landcover.composite")

BANDS = ["B02", "B03", "B04", "B08", "B11"]
BAND_NAMES = BANDS + ["src_day", "quality"]
BOA_OFFSET = 1000
OFFSET_FROM_BASELINE = 4.0


@dataclass(frozen=True)
class BandProgress:
    ready: int
    required: int
    scl_only: bool


@dataclass
class _FetchTiming:
    wait_s: float = 0.0
    intervals: list[tuple[float, float]] = field(default_factory=list)

    def active_time_and_peak(self) -> tuple[float, int]:
        events = sorted((t, delta) for start, end in self.intervals if end > start
                        for t, delta in ((start, 1), (end, -1)))
        elapsed = 0.0
        peak = active = 0
        previous = 0.0
        for t, delta in events:
            if active:
                elapsed += t - previous
            active += delta
            peak = max(peak, active)
            previous = t
        return elapsed, peak


@dataclass
class _BandTiming:
    load_s: float = 0.0
    read_s: float = 0.0
    normalize_s: float = 0.0
    cleanup_s: float = 0.0


def free_month_composites(tiles: list[str], year: int, month: int) -> list[tuple[Ref, int, str]]:
    """Free the disk of a month's full-tile composites, one ``.tif`` per tile (the ``.stats.json`` stays).
    Backend-aware: a composite on local storage is deleted (``"deleted"``); one on shared object storage is
    never deleted, only its local cache copy is dropped (``"evicted"``). Missing files are ignored.
    Returns ``(ref, size in bytes, action)`` per file freed."""
    freed: list[tuple[Ref, int, str]] = []
    for tile in tiles:
        tif = composite_path(tile, year, month)
        if tif.local_path() is not None:
            info = tif.stat()
            if info is not None and tif.delete():
                freed.append((tif, info.size, "deleted"))
            continue
        size = tif.evict()
        if size:
            freed.append((tif, size, "evicted"))
    return freed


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


def _fetch_files(fetcher: Fetcher, files: Iterable[tuple[Scene, str]], workers: int, timing: _FetchTiming,
                 on_file: Callable[[int, Fetched], None]) -> None:
    def fetch(scene: Scene, band: str) -> tuple[Fetched, float, float]:
        start = perf_counter()
        file = fetcher.fetch(scene.product_id, band, scene.assets[band])
        return file, start, perf_counter()

    def consume(i: int, result: tuple[Fetched, float, float]) -> None:
        file, start, end = result
        if file.nbytes:
            timing.intervals.append((start, end))
        on_file(i, file)

    jobs = enumerate(files)
    if workers == 1:
        for i, (scene, band) in jobs:
            file, start, end = fetch(scene, band)
            timing.wait_s += end - start
            consume(i, (file, start, end))
        return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: dict[Future[tuple[Fetched, float, float]], int] = {}

        def submit_next() -> None:
            job = next(jobs, None)
            if job is not None:
                i, (scene, band) = job
                pending[pool.submit(fetch, scene, band)] = i

        try:
            for _ in range(workers):
                submit_next()
            while pending:
                started_waiting = perf_counter()
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                timing.wait_s += perf_counter() - started_waiting
                for future in done:
                    i = pending.pop(future)
                    result = future.result()
                    submit_next()
                    consume(i, result)
        finally:
            for future in pending:
                future.cancel()


def _read_bands(fetcher: Fetcher, scene: Scene, shape: tuple[int, int],
                on_bytes: Callable[[int], None], workers: int, fetch_timing: _FetchTiming,
                band_timing: _BandTiming) -> np.ndarray:
    """(5, H, W) int16 at 10 m. B11 bilinear-upsampled; BOA offset applied; clipped at 0."""
    off = boa_offset(scene.processing_baseline)
    out = np.zeros((len(BANDS), *shape), dtype=np.int16)

    def consume(i: int, file: Fetched) -> None:
        path, nbytes = file
        on_bytes(nbytes)
        read_started = perf_counter()
        with rasterio.open(path) as ds:
            kw = {} if ds.shape == shape else {"out_shape": shape, "resampling": Resampling.bilinear}
            dn = ds.read(1, **kw)
        read_done = perf_counter()
        band_timing.read_s += read_done - read_started
        dn = dn.astype(np.int32)
        valid = dn > 0  # raw 0 is nodata; keep it 0 after the offset
        out[i] = np.where(valid, np.clip(dn - off, 0, np.iinfo(np.int16).max), 0)
        band_timing.normalize_s += perf_counter() - read_done

    _fetch_files(fetcher, ((scene, band) for band in BANDS), workers, fetch_timing, consume)
    return out


def _write_cog(out: "Ref | Path", stack: np.ndarray, transform: Affine, crs,
               names: list[str] | None = BAND_NAMES, *, threads: int | None = None) -> tuple[float, float]:
    """Return elapsed seconds for encoding and publishing the file, respectively."""
    profile = dict(driver="COG", dtype="int16", count=stack.shape[0], height=stack.shape[1],
                   width=stack.shape[2], crs=crs, transform=transform, compress="DEFLATE",
                   predictor=2, blocksize=512, overview_resampling="nearest")
    if threads is not None:
        profile["num_threads"] = threads
    with as_ref(out).write() as tmp:
        start = perf_counter()
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(stack)
            for i, name in enumerate(names or [], 1):
                dst.set_band_description(i, name)
        encoded = perf_counter()
    return encoded - start, perf_counter() - encoded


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
                plain_name: bool = False, *,
                on_bands: Callable[[BandProgress], None] | None = None,
                download_workers: int = 1, cog_threads: int | None = None) -> Ref | None:
    """Build one tile-month composite. Idempotent: returns the existing file if present.
    With ``window`` (col, row, w, h in 10 m pixels) planning is scoped to the window, so only
    acquisitions needed to cover it are band-fetched, and only the window is written (to a
    separate ``_win...`` file).
    Streaming: SCLs are deleted once read and each contributing product's raw directory is
    deleted right after it is applied; on a rerun of an existing composite leftovers from a
    crash are cleared too. ``keep_raw`` disables all deletion.
    ``on_bands`` reports files ready (including cache hits). The initial total covers
    only SCL masks; the full total is reported once the fill plan is known.
    ``download_workers`` caps simultaneous file fetches; raster reads, progress
    callbacks and output writes remain on the caller's thread.
    ``cog_threads`` overrides GDAL's thread count for lossless COG encoding."""
    if download_workers < 1:
        raise ValueError("download_workers must be positive")
    if cog_threads is not None and cog_threads < 1:
        raise ValueError("cog_threads must be positive")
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
    started = perf_counter()
    fetch_timing = _FetchTiming()
    band_timing = _BandTiming()
    transferred = 0
    bands_loaded = 0
    ready = 0
    required = len(month_scenes)
    scl_only = True

    def report_bands() -> None:
        if on_bands is not None:
            on_bands(BandProgress(ready, required, scl_only))

    def fetched(n: int) -> None:
        nonlocal transferred, ready
        transferred += n
        ready += 1
        report_bands()

    def load_bands(s: Scene, shape: tuple[int, int]) -> np.ndarray:
        nonlocal bands_loaded
        bands_loaded += 1
        load_started = perf_counter()
        data = _read_bands(fetcher, s, shape, fetched, download_workers, fetch_timing, band_timing)
        band_timing.load_s += perf_counter() - load_started
        return data

    report_bands()
    scl_data: dict[int, tuple[np.ndarray, Affine, object]] = {}

    def consume_scl(i: int, file: Fetched) -> None:
        scl_path, nbytes = file
        fetched(nbytes)
        scl_data[i] = _read_scl(scl_path)
        if not keep_raw:
            _discard_cached(scl_path)

    _fetch_files(fetcher, ((s, "SCL") for s in month_scenes), download_workers, fetch_timing, consume_scl)
    masks_ready = perf_counter()
    h20, w20 = scl_data[0][0].shape
    transform20, crs = scl_data[0][1], scl_data[0][2]
    shape = (h20 * 2, w20 * 2)
    transform10 = transform20 @ Affine.scale(0.5)

    acqs = [Acquisition(day=int(s.datetime[8:10]), scl=scl_data[i][0],
                        load_bands=(lambda s=s: load_bands(s, shape)))
            for i, s in enumerate(month_scenes)]
    if window is not None:
        window = clip_window(window, shape)
        transform10 = window_transform(RioWindow(*window), transform10)
    # Plan from SCLs alone, then stream: fetch bands per needed acquisition and delete its
    # raw files right after it is applied. Non-contributing scenes never get band-fetched.
    plan = plan_composite([a.scl for a in acqs], params_from_config(cfg), shape_10m=shape, crop=window)
    plan_ready = perf_counter()
    required += len(plan.needed) * len(BANDS)
    scl_only = False
    report_bands()

    def clear_acquisition(i: int) -> None:
        cleanup_started = perf_counter()
        cleanup_raw([month_scenes[i]])
        band_timing.cleanup_s += perf_counter() - cleanup_started

    wait_before_apply = fetch_timing.wait_s
    apply_started = perf_counter()
    result = apply_plan(plan, acqs, None if keep_raw else clear_acquisition)
    applied = perf_counter()

    stats = composite_stats(result, len(month_scenes), [s.product_id for s in month_scenes])
    stats.update(scenes_downloaded=bands_loaded, scenes_skipped=len(month_scenes) - bands_loaded,
                 mb_downloaded=round(transferred / 1e6, 3))
    composited = perf_counter()
    # the composite itself is the "done" marker, so it is written last (stats first)
    composite_stats_path(tile, year, month, window, plain_name).write_json(stats, indent=1)
    encode_s, publish_s = _write_cog(out, result.stack(), transform10, crs, threads=cog_threads)
    if not keep_raw:
        freed = cleanup_raw(month_scenes)
        log.info("%s %d-%02d: raw cache cleared (%.0f MB)", tile, year, month, freed / 1e6)
    fetch_active_s, peak_fetches = fetch_timing.active_time_and_peak()
    fetch_rate = f"{transferred / (1e6 * fetch_active_s):.1f} MB/s" if fetch_active_s else "n/a"
    log.info(
        "%s %d-%02d timing: workers=%d build=%.2fs masks=%.2fs plan=%.2fs bands_and_compose=%.2fs "
        "COG_encode=%.2fs COG_publish=%.2fs | fetch_wait=%.2fs fetch_active=%.2fs peak_fetches=%d "
        "CDSE-to-cache=%s COG_threads=%s",
        tile, year, month, download_workers, perf_counter() - started, masks_ready - started,
        plan_ready - masks_ready, composited - plan_ready, encode_s, publish_s,
        fetch_timing.wait_s, fetch_active_s, peak_fetches, fetch_rate,
        cog_threads if cog_threads is not None else "default",
    )
    band_wait_s = fetch_timing.wait_s - wait_before_apply
    pixel_apply_s = applied - apply_started - band_timing.load_s - band_timing.cleanup_s
    other_s = (apply_started - plan_ready) + (
        band_timing.load_s - band_wait_s - band_timing.read_s - band_timing.normalize_s
    )
    log.info(
        "%s %d-%02d band timing: fetch_wait=%.2fs read_resample=%.2fs normalize=%.2fs "
        "pixel_apply=%.2fs raw_cleanup=%.2fs stats=%.2fs other=%.2fs",
        tile, year, month, band_wait_s, band_timing.read_s, band_timing.normalize_s,
        pixel_apply_s, band_timing.cleanup_s, composited - applied, other_s,
    )
    log.info("%s %d-%02d: %d/%d scenes used, %d skipped (SCL only), %.0f MB downloaded, "
             "clean %.1f%% fallback %.1f%% nodata %.1f%%",
             tile, year, month, stats["scenes_used"], stats["scenes_available"],
             stats["scenes_skipped"], stats["mb_downloaded"], stats["pct_clean"], stats["pct_fallback"], stats["pct_nodata"])
    return out
