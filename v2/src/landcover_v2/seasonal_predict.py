"""Predict a class map from an anchor composite plus its lag composites (seasonal model)."""
from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, transform as window_transform

from landcover.backends import get_backend
from landcover.config import Config
from landcover.predict import COLORMAP, _write_cog, confidence_from_proba
from landcover.runs import model_dir, run_id
from landcover.storage import Ref, as_ref

from . import seasonal
from .features import required_halo
from .paths import seasonal_predictions_dir
from .predict import BLOCK, classify_features, infer_month
from .raster import read_padded
from .train import feature_names

log = logging.getLogger("landcover_v2.seasonal_predict")
_W: dict = {}


def check_seasonal_manifest(manifest: dict, cfg: Config) -> list[int]:
    """Refuse a config that is not the one the seasonal run was trained with; returns the run's lag offsets."""
    if manifest.get("kind") != "seasonal":
        raise ValueError("run is not a seasonal model")
    if cfg.seasonal is None:
        raise ValueError("the config has no `seasonal` section; use the config the run was trained with")
    if manifest["lag_offsets"] != list(cfg.seasonal.lag_offsets):
        raise ValueError(f"lag offsets {cfg.seasonal.lag_offsets} do not match the run's {manifest['lag_offsets']}")
    if manifest["features"] != feature_names(cfg):
        raise ValueError("features do not match model manifest; use the config the run was trained with")
    if {int(k) for k in manifest["classes"]} != set(cfg.classes.names):
        raise ValueError("class mapping does not match model manifest")
    return list(manifest["lag_offsets"])


def predict_seasonal_block(anchor: np.ndarray, lags: list[np.ndarray], model, groups: list[str], offsets: list[int],
                           month: int, halo: int, nodata: int, n_classes: int):
    """Padded anchor + padded lags (same shape) -> (classes (h, w), probabilities (n, h, w))."""
    _, feats = seasonal.compute_window(anchor, lags, month, groups, offsets)
    return classify_features(feats, anchor, model, halo, nodata, n_classes)


def _init(run_dir, manifest, images, groups, offsets, month, halo, nodata, n_classes, threads):
    _W.update(model=get_backend(manifest["backend"]).load(Path(run_dir), manifest["model_file"], n_threads=threads),
              ds=[rasterio.open(p) for p in images], groups=groups, offsets=offsets, month=month, halo=halo, nodata=nodata, n=n_classes)


def _work(win):
    c0, r0, w, h = win
    halo = _W["halo"]
    arrs = [read_padded(ds, r0 - halo, c0 - halo, h + 2 * halo, w + 2 * halo) for ds in _W["ds"]]
    cls, prob = predict_seasonal_block(arrs[0], arrs[1:], _W["model"], _W["groups"], _W["offsets"],
                                       _W["month"], halo, _W["nodata"], _W["n"])
    return win, cls, prob


def predict_seasonal(image: Path, lags: list[Path], cfg: Config, run: Ref, manifest: dict, month: int | None = None,
                     window: tuple[int, int, int, int] | None = None, out_dir: "Ref | Path | str | None" = None,
                     workers: int | None = None, block: int = BLOCK, force: bool = False,
                     confidence: str | None = None, classes_only: bool = False, wrap: bool = False) -> Ref:
    """Classify the anchor ``image`` using its ``lags`` (in the run's lag-offset order). Pixels invalid in the
    anchor are nodata; pixels invalid in a lag are predicted with that lag's features missing. Writes the class
    map plus a ``<anchor stem>.json`` recording the model kind and the lag months used."""
    if confidence not in (None, "max", "margin"):
        raise ValueError(f"confidence must be None, 'max' or 'margin', not {confidence!r}")
    if classes_only and confidence:
        raise ValueError("classes_only cannot be combined with confidence (no probabilities are kept)")
    offsets = check_seasonal_manifest(manifest, cfg)
    image, lags = Path(image), [Path(x) for x in lags]
    month = month or infer_month(image)
    if month is None:
        raise ValueError(f"cannot infer the month from {image.name!r}; pass month explicitly")
    lag_months = seasonal.check_lag_months(image, lags, month, offsets, wrap=wrap)
    with rasterio.open(image) as src:
        if src.count != 7:
            raise ValueError(f"{image.name}: expected 7 bands, found {src.count}")
        H, W = src.height, src.width
        grid = (src.crs, src.transform, H, W)
        col, row, ww, wh = window or (0, 0, W, H)
        if not (0 <= col < W and 0 <= row < H and ww > 0 and wh > 0 and col + ww <= W and row + wh <= H):
            raise ValueError(f"window {window} is outside the image ({W} x {H})")
        profile = dict(driver="GTiff", dtype="uint8", height=wh, width=ww, crs=src.crs,
                       transform=window_transform(Window(col, row, ww, wh), src.transform),
                       nodata=cfg.classes.nodata, tiled=True, blockxsize=512, blockysize=512, compress="deflate")
    for lag in lags:
        with rasterio.open(lag) as ds:
            if ds.count != 7 or (ds.crs, ds.transform, ds.height, ds.width) != grid:
                raise ValueError(f"lag image {lag.name!r} is not a 7-band composite on the anchor's grid")
    suffix = f"_win{col}_{row}_{ww}x{wh}" if window else ""
    out_dir = as_ref(out_dir) if out_dir else seasonal_predictions_dir(run)
    out = out_dir / f"{image.stem}{suffix}_class.tif"
    prob_p, conf_p = out.sibling(out.name.replace("_class", "_proba")), out.sibling(out.name.replace("_class", "_confidence"))
    meta_p = out.sibling(out.name.replace("_class.tif", ".json"))
    if out.exists() and (classes_only or prob_p.exists()) and (confidence is None or conf_p.exists()) and not force:
        log.info("%s: prediction exists, skipping", out.name)
        return out

    groups, nodata = list(cfg.features.groups), cfg.classes.nodata
    halo = required_halo(seasonal.split_groups(groups)[0])
    n_classes = len(cfg.classes.names)
    wins = [(c, r, min(block, col + ww - c), min(block, row + wh - r))
            for r in range(row, row + wh, block) for c in range(col, col + ww, block)]
    workers = max(1, min(workers or max(1, min((os.cpu_count() or 2) - 2, 8)), len(wins)))
    log.info("%s month %02d + lags %s: %d x %d px, %d blocks, %d workers", image.name, month, lag_months, ww, wh,
             len(wins), workers)
    result = np.full((wh, ww), nodata, np.uint8)
    prob = None if classes_only else np.full((n_classes, wh, ww), nodata, np.uint8)

    def put(win, cls, p):
        c, r, w, h = win
        result[r - row:r - row + h, c - col:c - col + w] = cls
        if prob is not None:
            prob[:, r - row:r - row + h, c - col:c - col + w] = p

    with model_dir(run, manifest["model_file"]) as mdir:
        args = (str(mdir), manifest, [str(image), *map(str, lags)], groups, offsets, month, halo, nodata, n_classes,
                0 if workers == 1 else 1)
        if workers == 1:
            _init(*args)
            for i, win in enumerate(wins, 1):
                put(*_work(win))
                log.info("block %d/%d done", i, len(wins))
        else:
            with ProcessPoolExecutor(workers, initializer=_init, initargs=args) as ex:
                for i, res in enumerate(ex.map(_work, wins), 1):
                    put(*res)
                    log.info("block %d/%d done", i, len(wins))

    if prob is not None:
        _write_cog(prob_p, prob, profile)
    if confidence:
        _write_cog(conf_p, confidence_from_proba(prob, confidence, nodata), profile)
    meta_p.write_json({"model_kind": "seasonal", "run": run_id(run), "anchor": image.name, "month": month,
                       "classes": {str(c): n for c, n in cfg.classes.names.items()}, "nodata": nodata,
                       "lag_offsets": offsets, "lag_images": [x.name for x in lags], "lag_months": lag_months,
                       "window": list(window) if window else None,
                       "created": datetime.now(timezone.utc).isoformat()}, indent=2)
    _write_cog(out, result, profile, COLORMAP)  # last: marks the prediction complete
    log.info("wrote %s", out)
    return out
