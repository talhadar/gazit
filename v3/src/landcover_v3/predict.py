"""Predict a full tile-month into a 5-class uint8 map (255 where the anchor composite is missing)."""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.windows import Window

from contextlib import ExitStack

from .features import (HALO, LAGS, QUALITY_NODATA, real_lag_month, seasonal_features,
                       seasonal_names, single_features, yearly_features, yearly_names, real_year, enough_months)
from .paths import composite_path, prediction_meta_path, prediction_path
from .train import correct_priors
from .runs import read_manifest, resolve_run
from .storage import Ref
from .tileio import blocks, read_lags, read_padded, read_series

log = logging.getLogger("landcover_v3.predict")
NODATA = 255


FALLBACK_OFFSETS = (0, -1, 1)       # months relative to M-k: the exact month first, then M-k-1, then M-k+1


def resolve_lags(tile: str, year: int, month: int) -> dict[int, dict]:
    """Real-date lags of the anchor: per lag the wanted month and the month used (None if no composite is
    within M-k+-1)."""
    out = {}
    for k in LAGS:
        wanted = real_lag_month((year, month), k)
        used = next((c for c in (real_lag_month(wanted, -o) if o else wanted for o in FALLBACK_OFFSETS)
                     if composite_path(tile, *c).exists()), None)
        fmt = lambda c: None if c is None else f"{c[0]}-{c[1]:02d}"  # noqa: E731
        out[k] = {"wanted": fmt(wanted), "used": fmt(used), "_used": used}
    return out


def resolve_year(tile: str, year: int, month: int) -> list[dict]:
    """The real 12-month stack M-11..M of a yearly map: per month whether its composite exists."""
    return [{"month": c, "label": f"{c[0]}-{c[1]:02d}", "exists": composite_path(tile, *c).exists()}
            for c in real_year((year, month))]


def predict_tile_month(run: Ref | str, tile: str, year: int, month: int, mode: str = "single") -> Ref:
    run = resolve_run(run)
    manifest = read_manifest(run)
    if manifest["mode"] != mode:
        raise ValueError(f"run {run.name} is a {manifest['mode']!r} model, not {mode!r}")
    comp = composite_path(tile, year, month)
    if not comp.exists():
        raise FileNotFoundError(f"no composite for {tile} {year}-{month:02d}; run `composites build`")
    with (run / manifest["model_file"]).read() as mp:
        booster = lgb.Booster(model_file=str(mp))
    prior = manifest.get("prior_correction")
    out = prediction_path(run.name, tile, year, month)
    lags = resolve_lags(tile, year, month) if mode == "seasonal" else {}
    stack_months = resolve_year(tile, year, month) if mode == "yearly" else []
    min_months = manifest.get("min_valid_months")
    used = [v["label"] for v in stack_months if v["exists"]]
    with ExitStack() as stack:
        cp = stack.enter_context(comp.read())
        src = stack.enter_context(rasterio.open(cp))
        lag_dss = {k: stack.enter_context(rasterio.open(stack.enter_context(composite_path(tile, *v["_used"]).read())))
                   for k, v in lags.items() if v["_used"]}
        year_dss = [stack.enter_context(rasterio.open(stack.enter_context(composite_path(tile, *v["month"]).read())))
                    if v["exists"] else None for v in stack_months]
        profile = dict(driver="GTiff", height=src.height, width=src.width, count=1, dtype="uint8", crs=src.crs,
                       transform=src.transform, nodata=NODATA, tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate")
        with out.write() as staged, rasterio.open(staged, "w", **profile) as dst:
            dst.update_tags(run=run.name, mode=mode, tile=tile, month=f"{year}-{month:02d}")
            if lags:
                dst.update_tags(lags=",".join(f"{k}:{v['used']}" for k, v in lags.items()))
            if stack_months:
                dst.update_tags(months_used=",".join(used))
            for r0, c0, h, w in blocks(src.shape):
                padded = read_padded(src, r0, c0, h, w)
                names, f = single_features(padded, month)
                f = f[HALO:HALO + h, HALO:HALO + w]
                if mode == "seasonal":
                    f = seasonal_features(f, read_lags(lag_dss, r0, c0, h, w))
                    names = seasonal_names(names)
                elif mode == "yearly":
                    f = yearly_features(f, read_series(year_dss, r0, c0, h, w), [v["month"][1] for v in stack_months])
                    names = yearly_names(names)
                if names != manifest["features"]:
                    raise ValueError("feature set of the run does not match this code; retrain")
                valid = padded[6, HALO:HALO + h, HALO:HALO + w] < QUALITY_NODATA
                if mode == "yearly":
                    valid &= enough_months(f, names, min_months)
                pred = np.full((h, w), NODATA, np.uint8)
                if valid.any():
                    proba = booster.predict(f[valid])
                    if prior:
                        proba = correct_priors(proba, prior["weights"])
                    pred[valid] = proba.argmax(1).astype(np.uint8)
                dst.write(pred, 1, window=Window(c0, r0, w, h))
    if lags:
        prediction_meta_path(run.name, tile, year, month).write_json(
            {"run": run.name, "tile": tile, "month": f"{year}-{month:02d}",
             "lags": {f"M-{k}": {"wanted": v["wanted"], "used": v["used"]} for k, v in lags.items()}}, indent=2)
    if stack_months:
        prediction_meta_path(run.name, tile, year, month).write_json(
            {"run": run.name, "tile": tile, "month": f"{year}-{month:02d}", "min_valid_months": min_months,
             "months_used": used, "months_missing": [v["label"] for v in stack_months if not v["exists"]]}, indent=2)
    log.info("wrote %s", out)
    return out
