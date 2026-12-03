"""SCL water-share sidecars: per tile-month, the share of valid observations that Sentinel-2 SCL classes as water.

Computed from the SCL layers alone (no band is read) at 10 m and written next to the composite, whose band layout
is unchanged. "Valid" is exactly the compositing definition (``bad_mask_20m``: ``scl_bad`` plus the dilated cloud
classes), so a pixel the composite would reject is not counted either as water or as not water.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import rasterio
from rasterio.transform import Affine

from landcover.composite_core import CompositeParams, bad_mask_20m
from landcover.composite_io import scenes_for_month
from landcover.lags import lag_month
from landcover.paths import raw_dir
from landcover.s3fetch import Fetcher
from landcover.search import Scene

from .config import Config
from .paths import water_share_path
from .raster import Grid, stored_hash, write_cog

log = logging.getLogger("landcover_v3")


def composite_params(cfg: Config) -> CompositeParams:
    c = cfg.compositing
    return CompositeParams(scl_bad=frozenset(c.scl_bad), dilate_classes=frozenset(c.dilate_classes),
                           dilation_px=c.dilation_px_20m)


def water_share_20m(scls: Sequence[np.ndarray], params: CompositeParams, water_class: int = 6
                    ) -> np.ndarray:
    """Per-pixel (water observations / valid observations) over a month's SCLs at 20 m; NaN without a valid
    observation (float32)."""
    if not scls:
        raise ValueError("no SCL layers")
    water = np.zeros(scls[0].shape, np.uint16)
    valid = np.zeros(scls[0].shape, np.uint16)
    for scl in scls:
        if scl.shape != scls[0].shape:
            raise ValueError("SCL shapes differ")
        ok = ~bad_mask_20m(scl, params)
        valid += ok
        water += ok & (scl == water_class)
    share = np.full(valid.shape, np.nan, np.float32)
    np.divide(water, valid, out=share, where=valid > 0, dtype=np.float32)
    return share


def upsample(a: np.ndarray, scale: int = 2) -> np.ndarray:
    return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)


def water_fingerprint(cfg: Config, product_ids: Sequence[str]) -> str:
    """Hash of what shapes a sidecar: invalid-SCL settings, water class and the month's scene set."""
    payload = {"compositing": cfg.compositing.model_dump(mode="json"), "water_class": cfg.water.water_class,
               "products": sorted(product_ids)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _read_scl(fetcher: Fetcher, scene: Scene, keep_raw: bool) -> tuple[np.ndarray, Affine, object]:
    path, _ = fetcher.fetch(scene.product_id, "SCL", scene.assets["SCL"])
    with rasterio.open(path) as ds:
        out = ds.read(1), ds.transform, ds.crs
    try:  # only ever delete from the raw cache, never a foreign source file
        if not keep_raw and path.is_file() and path.resolve().is_relative_to(raw_dir().resolve()):
            path.unlink()
    except OSError as e:
        log.warning("could not delete %s: %s", path, e)
    return out


def build_water_share(tile: str, year: int, month: int, scenes: list[Scene], fetcher: Fetcher, cfg: Config,
                      force: bool = False, keep_raw: bool = False) -> str:
    """Write one tile-month sidecar. Returns "built", "skipped" (present and current) or "missing" (no scenes)."""
    month_scenes = scenes_for_month(scenes, year, month)
    if not month_scenes:
        log.warning("%s %d-%02d: no scenes in catalogue", tile, year, month)
        return "missing"
    out = water_share_path(tile, year, month)
    fp = water_fingerprint(cfg, [s.product_id for s in month_scenes])
    if not force and out.exists() and stored_hash(out) == fp:
        log.info("%s %d-%02d: water share is current, skipping", tile, year, month)
        return "skipped"
    scls, transform, crs = [], None, None
    for s in month_scenes:
        scl, transform, crs = _read_scl(fetcher, s, keep_raw)
        scls.append(scl)
    share = water_share_20m(scls, composite_params(cfg), cfg.water.water_class)
    share10 = upsample(share)
    grid = Grid(transform @ Affine.scale(0.5), crs, share10.shape)
    write_cog(out, share10, grid, ["water_share"], dtype="float32",
              tags={"inputs_hash": fp, "scenes": str(len(month_scenes)), "water_class": str(cfg.water.water_class)})
    log.info("%s %d-%02d: water share from %d scenes, mean %.2f%% of valid pixels, no valid observation %.1f%%",
             tile, year, month, len(month_scenes), 100 * float(np.nanmean(share)) if np.isfinite(share).any() else 0,
             100 * float(np.isnan(share).mean()))
    return "built"


def backfill_plan(cfg: Config, tiles: Sequence[str] | None = None) -> list[tuple[str, int, int]]:
    """(tile, year, month) to compute: every month of ``cfg.year`` for the training and holdout tiles, plus the
    ``water.extra`` months with their lag months (``water.lags`` back from each). ``tiles`` restricts the plan."""
    wanted = [*cfg.tiles.train, *cfg.tiles.holdout]
    plan: dict[tuple[str, int, int], None] = {(t, cfg.year, m): None for t in wanted for m in range(1, 13)}
    for ex in cfg.water.extra:
        for ym in ex.months:
            y, m = int(ym[:4]), int(ym[5:])
            plan[(ex.tile, y, m)] = None
            for k in cfg.water.lags:
                plan[(ex.tile, *lag_month(y, m, k))] = None
    out = sorted(plan)
    return [p for p in out if tiles is None or p[0] in tiles]


@dataclass
class BackfillSummary:
    built: int = 0
    skipped: int = 0
    missing: list[tuple[str, int, int]] = field(default_factory=list)
    failed: list[tuple[str, int, int, str]] = field(default_factory=list)


def backfill_water(plan: Sequence[tuple[str, int, int]], scenes_for, fetcher: Fetcher, cfg: Config,
                   force: bool = False, keep_raw: bool = False) -> BackfillSummary:
    """Compute the sidecars of a plan. ``scenes_for(tile, year)`` gives the scene table. One failing month never
    stops the run (a rerun resumes, as present sidecars are skipped)."""
    s = BackfillSummary()
    tables: dict[tuple[str, int], list[Scene]] = {}
    for i, (tile, year, month) in enumerate(plan, 1):
        log.info("[%d/%d] %s %d-%02d", i, len(plan), tile, year, month)
        try:
            if (tile, year) not in tables:
                tables[(tile, year)] = scenes_for(tile, year)
            r = build_water_share(tile, year, month, tables[(tile, year)], fetcher, cfg, force, keep_raw)
        except Exception as e:  # network drops etc.
            log.error("%s %d-%02d failed: %s", tile, year, month, e)
            s.failed.append((tile, year, month, str(e)))
            continue
        if r == "built":
            s.built += 1
        elif r == "skipped":
            s.skipped += 1
        else:
            s.missing.append((tile, year, month))
    log.info("water backfill done: built %d, current %d, no scenes %d, failed %d of %d tile-months",
             s.built, s.skipped, len(s.missing), len(s.failed), len(plan))
    for t, y, m in s.missing:
        log.warning("no scenes: %s %d-%02d", t, y, m)
    for t, y, m, err in s.failed:
        log.error("FAILED: %s %d-%02d: %s", t, y, m, err)
    return s
