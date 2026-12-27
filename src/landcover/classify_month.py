"""Classify one month of an area: buffered mosaics -> prediction -> mask and crop to the polygon.

The model runs on an unmasked mosaic with a 16 px margin so that pixels at the polygon edge are classified from
real neighbouring imagery. Afterwards the class map and a slim day/quality raster are masked and cropped to the polygon's
bounding box, so they end up on an identical grid, and the buffered intermediates are deleted.

The default single-image predictor runs ``landcover_v2`` as a subprocess. The yearly predictor uses
the shared v1 inference on a calendar-ordered rolling 12-month stack.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry.base import BaseGeometry

from . import classmap_store
from . import urban_greenery as urban
from .aoi import GridTile, target_epsg
from .composite_core import QUALITY_NODATA
from .imagery import PREVIEW_SUFFIX, write_preview
from .mosaic import MosaicResult, mosaic_month, polygon_mask, project_geometry, target_grid
from .paths import composite_path
from .predict import _write_cog as _write_class_cog
from .storage import Ref

log = logging.getLogger("landcover.classify_month")

DAY_BAND, QUALITY_BAND = 6, 7  # 1-based bands of the buffered image
# Version of the class map store key. Bump it on ANY change that affects the output pixels (buffer, mosaic,
# crop, compositing, class remapping): old entries are then orphaned, never reused.
CLASSMAP_VERSION = 1
PREDICT_BUFFER_PX = 16  # the model's feature halo (15 px) plus one pixel of margin
YEARLY_BLOCK = 256  # small enough that every process gets several blocks of a city-sized area
# A predictor takes (buffered image, month, work dir) and returns the class map it wrote (+ optional manifest).
# A seasonal predictor also takes ``lags``: the buffered lag mosaics, in the run's lag-offset order.
Predictor = Callable[..., Path]


class ClassifyError(RuntimeError):
    """The prediction step failed or produced something unusable."""


@contextmanager
def _yearly_model_dir(run_ref, manifest: dict, out_dir: Path):
    from .runs import model_dir

    filename = manifest["model_file"]
    with model_dir(run_ref, filename) as mdir:
        if manifest["backend"] == "lightgbm":
            raw = (mdir / filename).read_bytes()
            if b"\r\n" in raw and raw.startswith((b"tree\n", b"tree\r\n")):
                normalized = raw.replace(b"\r\n", b"\n")
                sizes = re.search(rb"(?m)^tree_sizes=([^\r\n]+)", raw)
                raw_trees = [m.start() for m in re.finditer(rb"(?m)^Tree=\d+", raw)]
                lf_trees = [m.start() for m in re.finditer(rb"(?m)^Tree=\d+", normalized)]
                if sizes and len(raw_trees) > 1 and len(lf_trees) > 1:
                    first_size = int(sizes.group(1).split()[0])
                    if raw_trees[1] - raw_trees[0] != first_size == lf_trees[1] - lf_trees[0]:
                        with tempfile.TemporaryDirectory(prefix=".yearly-model-", dir=out_dir) as d:
                            (Path(d) / filename).write_bytes(normalized)
                            yield Path(d)
                        return
        yield mdir


@dataclass
class ClassifiedMonth:
    quality: Path
    class_map: Path
    stats_path: Path
    stats: dict
    class_manifest: Path | None = None
    reused: bool = False  # copied from the class map store instead of classified
    urban_class_map: Path | None = None  # the urban greenery cleanup of class_map, when requested


def v2_predictor(model_run: "str | Path", v2_config: Path, *, refine_run: "str | Path | None" = None,
                 builtup_config: Path | None = None, workers: int | None = None) -> Predictor:
    """Predictor that runs ``python -m landcover_v2 predict --classes-only`` in a subprocess.

    Called with ``lags`` (seasonal runs) it passes them as ``--lags``, in order."""
    v2_src = Path(__file__).resolve().parents[2] / "v2" / "src"

    def run(image: Path, month: int, out_dir: Path, lags: "list[Path] | None" = None) -> Path:
        cmd = [sys.executable, "-m", "landcover_v2", "predict", "--config", str(v2_config), "--run", str(model_run),
               "--image", str(image), "--month", str(month), "--out-dir", str(out_dir), "--classes-only", "--force"]
        if workers:
            cmd += ["--workers", str(workers)]
        if lags:
            cmd += ["--lags", *map(str, lags)]
        if refine_run:
            cmd += ["--refine-run", str(refine_run)]
            if builtup_config:
                cmd += ["--builtup-config", str(builtup_config)]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(v2_src), env.get("PYTHONPATH")]))
        log.info("running %s", " ".join(cmd))
        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0:
            raise ClassifyError(f"landcover_v2 predict exited with code {proc.returncode}")
        suffix = "_refined_class.tif" if refine_run else "_class.tif"
        out = out_dir / f"{image.stem}{suffix}"
        if not out.exists():
            raise ClassifyError(f"predictor did not write {out.name}")
        return out

    return run


def _available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def yearly_predictor(model_run: "Ref | str | Path", model_config: Path, *,
                     workers: int | None = None) -> tuple[Predictor, int]:
    """Return a compatible v1 predictor and its required mosaic buffer.

    Blocks are predicted in ``workers`` processes (default: one per available CPU)."""
    from .config import load_config
    from .features import required_halo
    from .predict import _W, COLORMAP, _block_file, _init_worker, _work, check_compatibility
    from .runs import read_manifest, resolve_run

    cfg = load_config(model_config)
    run_ref = resolve_run(model_run)
    manifest = read_manifest(run_ref)
    check_compatibility(manifest, cfg)
    groups = list(cfg.features.groups)
    halo = required_halo(groups)

    def run(image: Path, month: int, out_dir: Path, *, images: list[Path]) -> Path:
        if len(images) != 12:
            raise ClassifyError(f"yearly prediction needs 12 composites, got {len(images)}")
        with rasterio.open(image) as anchor:
            shape = (anchor.height, anchor.width)
            grid = (anchor.crs, anchor.transform, shape)
            profile = dict(driver="GTiff", dtype="uint8", height=anchor.height, width=anchor.width,
                           crs=anchor.crs, transform=anchor.transform, nodata=cfg.classes.nodata,
                           tiled=True, blockxsize=512, blockysize=512, compress="deflate")
        for path in images:
            with rasterio.open(path) as src:
                if src.count != 7 or (src.crs, src.transform, (src.height, src.width)) != grid:
                    raise ClassifyError(f"{path.name}: expected 7 bands on the anchor grid")
        classes = np.full(shape, cfg.classes.nodata, dtype=np.uint8)
        wins = [(col, row, min(YEARLY_BLOCK, shape[1] - col), min(YEARLY_BLOCK, shape[0] - row))
                for row in range(0, shape[0], YEARLY_BLOCK) for col in range(0, shape[1], YEARLY_BLOCK)]
        n = min(workers or _available_cpus(), len(wins), 61)  # 61: the Windows process pool limit
        log.info("predicting %d x %d px: %d blocks, %d process(es)", shape[1], shape[0], len(wins), n)
        with _yearly_model_dir(run_ref, manifest, out_dir) as mdir, \
                tempfile.TemporaryDirectory(prefix=".yearly-blocks-", dir=out_dir) as blocks:
            init = (str(mdir), manifest, images, groups, halo, cfg.classes.nodata, shape,
                    len(cfg.classes.names), blocks)

            def collect(done):
                step = max(1, len(wins) // 10)
                for i, win in enumerate(done, 1):
                    col, row, w, h = win
                    with np.load(_block_file(Path(blocks), win)) as z:
                        classes[row:row + h, col:col + w] = z["cls"]
                    if i % step == 0 or i == len(wins):
                        log.info("predicted block %d/%d", i, len(wins))

            if n > 1:  # spawn: forking after GDAL has started threads can deadlock
                with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_init_worker,
                                         initargs=init) as pool:
                    collect(pool.map(_work, wins))
            else:
                _init_worker(*init)
                try:
                    collect(map(_work, wins))
                finally:
                    _W.clear()
        out = out_dir / f"{image.stem}_class.tif"
        _write_class_cog(out, classes, profile, COLORMAP)
        out.with_name(out.name.replace("_class.tif", ".json")).write_text(json.dumps({
            "model_kind": "yearly", "model_run": str(model_run),
            "classes": cfg.classes.names, "window_months": [p.stem[-6:] for p in images],
        }, indent=2))
        return out

    return run, max(PREDICT_BUFFER_PX, halo)


def _write_quality(path: Path, day: np.ndarray, quality: np.ndarray, transform, crs) -> None:
    """2-band uint8 raster: band 1 acquisition day, band 2 quality (``QUALITY_NODATA`` = no data)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    profile = dict(driver="GTiff", dtype="uint8", count=2, height=day.shape[0], width=day.shape[1], crs=crs,
                   transform=transform, tiled=True, blockxsize=512, blockysize=512, compress="deflate")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(day, 1)
        dst.write(quality, 2)
        dst.set_band_description(1, "day")
        dst.set_band_description(2, "quality")
    tmp.replace(path)


def crop_to_polygon(aoi: BaseGeometry, image: Path, class_map: Path, out_quality: Path | None, out_class: Path, *,
                    buffer_px: int = PREDICT_BUFFER_PX) -> tuple[int, int]:
    """Cut the buffer off ``image`` and ``class_map`` (both on the buffered grid) and blank everything outside
    the polygon: the class nodata in the class map; day 0 and quality ``QUALITY_NODATA`` in the 2-band quality
    raster (acquisition day, quality) that replaces the full image. ``out_quality=None`` writes the class map
    only. Returns the (height, width) of the outputs."""
    epsg = target_epsg(aoi)
    poly = project_geometry(aoi, 4326, epsg)
    transform, height, width = target_grid(poly)
    inside = polygon_mask(poly, transform, height, width)
    win = Window(buffer_px, buffer_px, width, height)

    with rasterio.open(image) as src:
        if src.height != height + 2 * buffer_px or src.width != width + 2 * buffer_px:
            raise ClassifyError(f"{image.name}: size {src.width}x{src.height} does not match the polygon grid "
                                f"plus a {buffer_px} px buffer")
        day = src.read(DAY_BAND, window=win)
        quality = src.read(QUALITY_BAND, window=win)
        out_tr = src.window_transform(win)
        crs = src.crs
        image_tr = src.transform
    if abs(out_tr.c - transform.c) > 1e-6 or abs(out_tr.f - transform.f) > 1e-6:
        raise ClassifyError(f"{image.name}: grid origin differs from the polygon grid")
    day = np.where(inside, day, 0).astype(np.uint8)
    quality = np.where(inside, quality, QUALITY_NODATA).astype(np.uint8)

    with rasterio.open(class_map) as src:
        if (src.height, src.width) != (height + 2 * buffer_px, width + 2 * buffer_px) or src.transform != image_tr:
            raise ClassifyError(f"{class_map.name}: not on the same grid as {image.name}")
        classes = src.read(1, window=win)
        nodata = src.nodata if src.nodata is not None else 255
        try:
            colormap = src.colormap(1)
        except ValueError:
            colormap = None
        profile = dict(driver="GTiff", dtype=src.dtypes[0], height=height, width=width, crs=src.crs,
                       transform=out_tr, nodata=nodata, tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate")
    classes[~inside] = int(nodata)

    if out_quality is not None:
        _write_quality(out_quality, day, quality, out_tr, crs)
    _write_class_cog(out_class, classes, profile, colormap)
    return height, width


def classify_month(aoi: BaseGeometry, tiles: list[GridTile], year: int, month: int, out_dir: Path, name: str,
                   predictor: Predictor, *, composite_for=composite_path,
                   buffer_px: int = PREDICT_BUFFER_PX, model_run: "str | Path | None" = None,
                   refine_run: "str | Path | None" = None, reuse: bool = True,
                   publish: bool = True, lag_months: "list[tuple[int, int]] | None" = None,
                   yearly_months: "list[tuple[int, int]] | None" = None,
                   urban_greenery: bool = False, mosaic_cache: Path | None = None) -> ClassifiedMonth:
    """Mosaic (buffered, unmasked), predict, then crop both outputs to the polygon.

    Writes the quality raster, class map, Sentinel preview and stats into ``out_dir``;
    the buffered intermediates live in ``out_dir/work`` and are removed afterwards.

    With ``model_run`` (and ``refine_run``) the class map store is used: a finished month for the same polygon,
    ``CLASSMAP_VERSION`` and model is copied into ``out_dir`` instead of classified (``reuse=False`` skips that
    lookup), and a freshly classified month is published to it (``publish=False`` never writes the store, e.g.
    for a partial month).

    ``lag_months`` ((year, month) in the seasonal run's lag-offset order) makes the month seasonal: each lag is
    mosaicked onto the anchor's buffered grid and handed to the predictor, and the lag months are recorded in the
    stats. The store key is the run id, so a seasonal and a single-image map of one month never collide.

    ``yearly_months`` is the calendar-ordered rolling window from ``predict.window_months``. Every selected
    tile-month must exist; results use the same run-keyed store as other models.

    ``urban_greenery`` (yearly only) also writes ``<stem>_urban_class.tif``: the class map with urban greenery
    relabelled ``other`` (see ``landcover.urban_greenery``); the plain class map is unchanged. The rule sees the
    polygon plus ``urban_greenery.CONTEXT_PX`` of surroundings, and such months use their own store variant.

    ``mosaic_cache`` (yearly only) is a folder where the window mosaics are kept, so that the next month builds
    only the ones it does not share. It must only be shared by runs of the same area, tiles and buffer; mosaics
    older than the current window are removed from it.
    """
    out_dir = Path(out_dir)
    stem = f"{name}_{year}{month:02d}"
    if urban_greenery:
        if yearly_months is None:
            raise ClassifyError("the urban greenery cleanup needs a yearly model")
        buffer_px = max(buffer_px, urban.CONTEXT_PX)
    entry = (classmap_store.entry_ref(aoi, model_run, refine_run, CLASSMAP_VERSION,
                                      urban.VARIANT if urban_greenery else None)
             if model_run is not None else None)
    if entry is not None and reuse and classmap_store.is_complete(entry, year, month):
        try:
            copied = {p.name: p for p in classmap_store.copy_entry(entry, year, month, out_dir, name)}
            urban_map = copied.get(f"{stem}{urban.CLASS_SUFFIX}")
            if urban_greenery and urban_map is None:
                raise FileNotFoundError(f"{entry}: the urban greenery class map is missing")
        except FileNotFoundError as e:     # stats without its rasters (purged by hand): treat as a miss
            log.warning("%s: ignoring damaged store entry (%s)", stem, e)
        else:
            stats_path = copied[f"{stem}.stats.json"]
            log.info("%s: reused class map from %s", stem, entry)
            return ClassifiedMonth(copied[f"{stem}_quality.tif"], copied[f"{stem}_class.tif"], stats_path,
                                   json.loads(stats_path.read_text()), copied.get(f"{stem}_class.json"), reused=True,
                                   urban_class_map=urban_map if urban_greenery else None)
    if yearly_months is not None:
        from .predict import window_months
        from .storage import as_ref
        if yearly_months != window_months(year, month) or lag_months:
            raise ClassifyError("yearly months must be the 12 calendar-ordered rolling months without lags")
        missing = [f"{t.name} {y}-{m:02d}" for y, m in yearly_months for t in tiles
                   if not as_ref(composite_for(t.name, y, m)).exists()]
        if missing:
            raise ClassifyError(f"missing composites: {', '.join(missing)}; run composite first")
    work_root = out_dir / "work"
    root_existed = work_root.exists()
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{stem}-", dir=work_root))
    try:
        return _classify_uncached(aoi, tiles, year, month, out_dir, name, predictor, composite_for,
                                  buffer_px, lag_months, yearly_months, entry, publish, work, stem, urban_greenery,
                                  mosaic_cache)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if not root_existed and work_root.exists() and not any(work_root.iterdir()):
            work_root.rmdir()


def _cached_mosaic(cache: Path, filename: str, build: Callable[[Path], MosaicResult]) -> tuple[MosaicResult, bool]:
    """The mosaic ``filename`` from ``cache``, building it if absent; also returns whether it was reused.

    Files are renamed into place, the image last, so an interrupted step never leaves a partial entry."""
    image = cache / filename
    stats = image.with_suffix(".stats.json")
    reused = image.exists() and stats.exists()
    if not reused:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            built = build(Path(tmp) / filename)
            built.stats_path.replace(stats)
            built.image.replace(image)
    return MosaicResult(image, stats, json.loads(stats.read_text())), reused


def _classify_uncached(aoi, tiles, year, month, out_dir, name, predictor, composite_for, buffer_px,
                       lag_months, yearly_months, entry, publish, work, stem, urban_greenery=False,
                       mosaic_cache=None):
    reused = 0

    def window_mosaic(y: int, m: int, path: Path) -> MosaicResult:
        nonlocal reused

        def build(out: Path) -> MosaicResult:
            return mosaic_month(aoi, tiles, y, m, out, mask=False, buffer_px=buffer_px, composite_for=composite_for)

        if mosaic_cache is None or yearly_months is None:
            return build(path)
        result, hit = _cached_mosaic(Path(mosaic_cache), f"{name}_{y}{m:02d}.tif", build)
        reused += hit
        return result

    buffered = window_mosaic(year, month, work / f"{stem}.tif")
    lag_images = []
    for ly, lm in lag_months or []:
        lag = mosaic_month(aoi, tiles, ly, lm, work / "lags" / f"{name}_{ly}{lm:02d}.tif", mask=False,
                           buffer_px=buffer_px, composite_for=composite_for)
        lag_images.append(lag.image)
    if yearly_months is not None:
        images = []
        for y, m in yearly_months:
            if (y, m) == (year, month):
                images.append(buffered.image)
            else:
                images.append(window_mosaic(y, m, work / "months" / f"{name}_{y}{m:02d}.tif").image)
        if mosaic_cache is not None:
            log.info("%s: reused %d of 12 mosaics from earlier months", stem, reused)
            oldest = "%d%02d" % min(yearly_months)
            for old in Path(mosaic_cache).iterdir():  # jobs run months in order: these are not needed again
                if old.is_file() and old.name.startswith(f"{name}_") and old.name[len(name) + 1:][:6] < oldest:
                    old.unlink()
        pred = Path(predictor(buffered.image, month, work, images=images))
    else:
        pred = Path(predictor(buffered.image, month, work, lags=lag_images) if lag_images
                    else predictor(buffered.image, month, work))
    if not pred.exists():
        raise ClassifyError(f"predictor returned {pred}, which does not exist")

    final_quality, final_class = out_dir / f"{stem}_quality.tif", out_dir / f"{stem}_class.tif"
    staged_quality, staged_class = work / final_quality.name, work / final_class.name
    src_manifest = pred.with_name(pred.name.replace("_class.tif", ".json"))
    meta = json.loads(src_manifest.read_text()) if src_manifest.exists() and src_manifest != pred else None
    cleaned = None
    if urban_greenery:      # before cropping: the predictor's buffered map may sit where the cropped one goes
        cleaned = work / f"{stem}_urban_buffered_class.tif"
        _clean_urban_greenery(pred, images, cleaned, (meta or {}).get("classes"))
    h, w = crop_to_polygon(aoi, buffered.image, pred, staged_quality, staged_class, buffer_px=buffer_px)
    final_preview = out_dir / f"{stem}{PREVIEW_SUFFIX}"
    staged_preview = work / final_preview.name
    write_preview(buffered.image, staged_preview, aoi=aoi, window=Window(buffer_px, buffer_px, w, h))
    final_urban = staged_urban = None
    relabelled = 0
    if cleaned is not None:
        final_urban = out_dir / f"{stem}{urban.CLASS_SUFFIX}"
        staged_urban = work / final_urban.name
        crop_to_polygon(aoi, buffered.image, cleaned, None, staged_urban, buffer_px=buffer_px)
        with rasterio.open(staged_class) as a, rasterio.open(staged_urban) as b:
            relabelled = int(np.count_nonzero(a.read(1) != b.read(1)))
    staged_quality.replace(final_quality)
    staged_class.replace(final_class)
    staged_preview.replace(final_preview)
    extra: list[Path] = []
    if staged_urban is not None:
        staged_urban.replace(final_urban)
        extra.append(final_urban)

    manifest = None
    if meta is not None:  # refined and yearly runs describe their classes here
        meta.update(class_map=final_class.name, quality=final_quality.name, window=None)
        manifest = final_class.with_suffix(".json")
        manifest.write_text(json.dumps(meta, indent=2))
        if final_urban is not None:
            urban_manifest = final_urban.with_suffix(".json")
            urban_manifest.write_text(json.dumps(dict(meta, class_map=final_urban.name, urban_greenery=dict(
                urban.settings(), relabelled_px=relabelled)), indent=2))
            extra.append(urban_manifest)

    stats: dict[str, Any] = dict(buffered.stats, width=w, height=h, buffer_px=0, masked=True, classified=True)
    if lag_months:
        stats["lag_months"] = [f"{ly}{lm:02d}" for ly, lm in lag_months]
    if yearly_months is not None:
        stats["model_kind"] = "yearly"
        stats["window_months"] = [f"{y}{m:02d}" for y, m in yearly_months]
    if final_urban is not None:
        stats["urban_greenery"] = dict(urban.settings(), relabelled_px=relabelled)
    stats_path = out_dir / f"{stem}.stats.json"
    stats_path.write_text(json.dumps(stats, indent=1))
    if entry is not None and publish:
        classmap_store.publish(entry, aoi, year, month,
                               [final_quality, final_class, final_preview, stats_path]
                               + ([manifest] if manifest else []) + extra)
        log.info("%s: published to %s", stem, entry)
    log.info("%s: classified, %d x %d px", stem, w, h)
    if final_urban is not None:
        log.info("%s: urban greenery: %d agricultural px relabelled other", stem, relabelled)
    return ClassifiedMonth(final_quality, final_class, stats_path, stats, manifest, urban_class_map=final_urban)


def _clean_urban_greenery(class_map: Path, images: list[Path], out: Path, names: dict | None) -> None:
    """Write ``class_map`` (buffered grid) with urban greenery relabelled, using the 12 aligned window images."""
    if not names:
        raise ClassifyError("the urban greenery cleanup needs the model's class names")
    try:
        codes = urban.codes_from_names(names)
        with rasterio.open(class_map) as src:
            classes, pixel_m = src.read(1), abs(src.transform.a)
            profile = dict(driver="GTiff", dtype=src.dtypes[0], height=src.height, width=src.width, crs=src.crs,
                           transform=src.transform, nodata=src.nodata, tiled=True, blockxsize=512,
                           blockysize=512, compress="deflate")
            try:
                colormap = src.colormap(1)
            except ValueError:
                colormap = None
        cleaned, _ = urban.clean(classes, images, codes, pixel_m)
    except ValueError as e:
        raise ClassifyError(f"urban greenery: {e}") from e
    _write_class_cog(out, cleaned, profile, colormap)
