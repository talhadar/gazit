"""Classify one month of an area: buffered mosaic -> single-image predict -> mask and crop both to the polygon.

The model runs on an unmasked mosaic with a 16 px margin so that pixels at the polygon edge are classified from
real neighbouring imagery. Afterwards the class map and a slim day/quality raster are masked and cropped to the polygon's
bounding box, so they end up on an identical grid, and the buffered intermediates are deleted.

The single-image predictor lives in ``landcover_v2``; this package never imports it, the default predictor
runs it as a subprocess (which also keeps Windows support simple).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry.base import BaseGeometry

from . import classmap_store
from .aoi import GridTile, target_epsg
from .composite_core import QUALITY_NODATA
from .mosaic import mosaic_month, polygon_mask, project_geometry, target_grid
from .paths import composite_path
from .predict import _write_cog as _write_class_cog

log = logging.getLogger("landcover.classify_month")

DAY_BAND, QUALITY_BAND = 6, 7  # 1-based bands of the buffered image
# Version of the class map store key. Bump it on ANY change that affects the output pixels (buffer, mosaic,
# crop, compositing, class remapping): old entries are then orphaned, never reused.
CLASSMAP_VERSION = 1
PREDICT_BUFFER_PX = 16  # the model's feature halo (15 px) plus one pixel of margin
# A predictor takes (buffered image, month, work dir) and returns the class map it wrote (+ optional manifest).
# A seasonal predictor also takes ``lags``: the buffered lag mosaics, in the run's lag-offset order.
Predictor = Callable[..., Path]


class ClassifyError(RuntimeError):
    """The prediction step failed or produced something unusable."""


@dataclass
class ClassifiedMonth:
    quality: Path
    class_map: Path
    stats_path: Path
    stats: dict
    class_manifest: Path | None = None
    reused: bool = False  # copied from the class map store instead of classified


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


def crop_to_polygon(aoi: BaseGeometry, image: Path, class_map: Path, out_quality: Path, out_class: Path, *,
                    buffer_px: int = PREDICT_BUFFER_PX) -> tuple[int, int]:
    """Cut the buffer off ``image`` and ``class_map`` (both on the buffered grid) and blank everything outside
    the polygon: the class nodata in the class map; day 0 and quality ``QUALITY_NODATA`` in the 2-band quality
    raster (acquisition day, quality) that replaces the full image. Returns the (height, width) of the outputs."""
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

    _write_quality(out_quality, day, quality, out_tr, crs)
    _write_class_cog(out_class, classes, profile, colormap)
    return height, width


def classify_month(aoi: BaseGeometry, tiles: list[GridTile], year: int, month: int, out_dir: Path, name: str,
                   predictor: Predictor, *, composite_for=composite_path,
                   buffer_px: int = PREDICT_BUFFER_PX, model_run: "str | Path | None" = None,
                   refine_run: "str | Path | None" = None, reuse: bool = True,
                   publish: bool = True, lag_months: "list[tuple[int, int]] | None" = None) -> ClassifiedMonth:
    """Mosaic (buffered, unmasked), predict, then crop both outputs to the polygon.

    Writes ``<name>_YYYYMM_quality.tif``, ``<name>_YYYYMM_class.tif`` and ``<name>_YYYYMM.stats.json`` into ``out_dir``;
    the buffered intermediates live in ``out_dir/work`` and are removed afterwards.

    With ``model_run`` (and ``refine_run``) the class map store is used: a finished month for the same polygon,
    ``CLASSMAP_VERSION`` and model is copied into ``out_dir`` instead of classified (``reuse=False`` skips that
    lookup), and a freshly classified month is published to it (``publish=False`` never writes the store, e.g.
    for a partial month).

    ``lag_months`` ((year, month) in the seasonal run's lag-offset order) makes the month seasonal: each lag is
    mosaicked onto the anchor's buffered grid and handed to the predictor, and the lag months are recorded in the
    stats. The store key is the run id, so a seasonal and a single-image map of one month never collide.
    """
    out_dir = Path(out_dir)
    stem = f"{name}_{year}{month:02d}"
    entry = (classmap_store.entry_ref(aoi, model_run, refine_run, CLASSMAP_VERSION)
             if model_run is not None else None)
    if entry is not None and reuse and classmap_store.is_complete(entry, year, month):
        try:
            copied = {p.name: p for p in classmap_store.copy_entry(entry, year, month, out_dir, name)}
        except FileNotFoundError as e:     # stats without its rasters (purged by hand): treat as a miss
            log.warning("%s: ignoring damaged store entry (%s)", stem, e)
        else:
            stats_path = copied[f"{stem}.stats.json"]
            log.info("%s: reused class map from %s", stem, entry)
            return ClassifiedMonth(copied[f"{stem}_quality.tif"], copied[f"{stem}_class.tif"], stats_path,
                                   json.loads(stats_path.read_text()), copied.get(f"{stem}_class.json"), reused=True)
    work = out_dir / "work" / stem
    work.mkdir(parents=True, exist_ok=True)
    buffered = mosaic_month(aoi, tiles, year, month, work / f"{stem}.tif", mask=False, buffer_px=buffer_px,
                            composite_for=composite_for)
    lag_images = []
    for ly, lm in lag_months or []:
        lag = mosaic_month(aoi, tiles, ly, lm, work / "lags" / f"{name}_{ly}{lm:02d}.tif", mask=False,
                           buffer_px=buffer_px, composite_for=composite_for)
        lag_images.append(lag.image)
    pred = Path(predictor(buffered.image, month, work, lags=lag_images) if lag_images
                else predictor(buffered.image, month, work))
    if not pred.exists():
        raise ClassifyError(f"predictor returned {pred}, which does not exist")

    final_quality, final_class = out_dir / f"{stem}_quality.tif", out_dir / f"{stem}_class.tif"
    h, w = crop_to_polygon(aoi, buffered.image, pred, final_quality, final_class, buffer_px=buffer_px)

    manifest = None
    src_manifest = pred.with_name(pred.name.replace("_class.tif", ".json"))
    if src_manifest.exists() and src_manifest != pred:  # refined runs describe their extra classes here
        meta = json.loads(src_manifest.read_text())
        meta.update(class_map=final_class.name, quality=final_quality.name, window=None)
        manifest = final_class.with_suffix(".json")
        manifest.write_text(json.dumps(meta, indent=2))

    stats = dict(buffered.stats, width=w, height=h, buffer_px=0, masked=True, classified=True)
    if lag_months:
        stats["lag_months"] = [f"{ly}{lm:02d}" for ly, lm in lag_months]
    stats_path = out_dir / f"{stem}.stats.json"
    stats_path.write_text(json.dumps(stats, indent=1))
    if entry is not None and publish:
        classmap_store.publish(entry, aoi, year, month,
                               [final_quality, final_class, stats_path] + ([manifest] if manifest else []))
        log.info("%s: published to %s", stem, entry)
    shutil.rmtree(work, ignore_errors=True)
    if work.parent.exists() and not any(work.parent.iterdir()):
        work.parent.rmdir()
    log.info("%s: classified, %d x %d px", stem, w, h)
    return ClassifiedMonth(final_quality, final_class, stats_path, stats, manifest)
