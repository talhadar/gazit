"""Predict a full tile-month into a 5-class uint8 map (255 where the anchor composite is missing)."""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.windows import Window

from .features import HALO, QUALITY_NODATA, single_features
from .paths import composite_path, prediction_path
from .train import correct_priors
from .runs import read_manifest, resolve_run
from .storage import Ref
from .tileio import blocks, read_padded

log = logging.getLogger("landcover_v3.predict")
NODATA = 255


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
    with comp.read() as cp, rasterio.open(cp) as src:
        profile = dict(driver="GTiff", height=src.height, width=src.width, count=1, dtype="uint8", crs=src.crs,
                       transform=src.transform, nodata=NODATA, tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate")
        with out.write() as staged, rasterio.open(staged, "w", **profile) as dst:
            dst.update_tags(run=run.name, mode=mode, tile=tile, month=f"{year}-{month:02d}")
            for r0, c0, h, w in blocks(src.shape):
                padded = read_padded(src, r0, c0, h, w)
                names, f = single_features(padded, month)
                if names != manifest["features"]:
                    raise ValueError("feature set of the run does not match this code; retrain")
                f = f[HALO:HALO + h, HALO:HALO + w]
                valid = padded[6, HALO:HALO + h, HALO:HALO + w] < QUALITY_NODATA
                pred = np.full((h, w), NODATA, np.uint8)
                if valid.any():
                    proba = booster.predict(f[valid])
                    if prior:
                        proba = correct_priors(proba, prior["weights"])
                    pred[valid] = proba.argmax(1).astype(np.uint8)
                dst.write(pred, 1, window=Window(c0, r0, w, h))
    log.info("wrote %s", out)
    return out
