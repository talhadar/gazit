"""Predict a class map from ONE monthly composite (optionally only a sub-window of it)."""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, transform as window_transform

from landcover.backends import get_backend
from landcover.config import Config
from landcover.predict import COLORMAP, _write_cog, confidence_from_proba
from landcover.runs import model_dir, read_manifest, resolve_run
from landcover.storage import Ref, as_ref

from .paths import single_predictions_dir
from .features import QUALITY_NODATA, compute_window, feature_names, required_halo
from .raster import read_padded

log = logging.getLogger("landcover_v2.predict")

BLOCK = 2048
_MONTH_RE = re.compile(r"_(\d{4})(\d{2})(?:[._]|$)")
_W: dict = {}


def infer_month(image: Path) -> int | None:
    m = _MONTH_RE.search(Path(image).stem)
    return int(m.group(2)) if m and 1 <= int(m.group(2)) <= 12 else None


def check_manifest(manifest: dict, cfg: Config) -> None:
    if manifest.get("kind") != "single_image":
        raise ValueError("run is not a v2 single-image model (use the v1 `predict` for annual runs)")
    if manifest["features"] != feature_names(cfg.features.groups):
        raise ValueError("features do not match model manifest; use the config the run was trained with")
    if {int(k) for k in manifest["classes"]} != set(cfg.classes.names):
        raise ValueError("class mapping does not match model manifest")


def predict_block(arr: np.ndarray, model, groups: list[str], month: int, halo: int, nodata: int,
                  n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """(7, h+2halo, w+2halo) padded image -> (uint8 classes (h, w), uint8 probabilities 0-100 (n, h, w))."""
    _, feats = compute_window(arr, month, groups)
    return classify_features(feats, arr, model, halo, nodata, n_classes)


def classify_features(feats: np.ndarray, arr: np.ndarray, model, halo: int, nodata: int,
                      n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Padded (h+2halo, w+2halo, F) features + padded anchor image -> (classes (h, w), probabilities (n, h, w));
    pixels invalid in the anchor are nodata."""
    if halo:
        feats, arr = feats[halo:-halo, halo:-halo], arr[:, halo:-halo, halo:-halo]
    h, w = feats.shape[:2]
    valid = (arr[6] < QUALITY_NODATA).ravel()
    cls = np.full(h * w, nodata, np.uint8)
    prob = np.full((n_classes, h * w), nodata, np.uint8)
    if valid.any():
        proba = model.predict_proba(feats.reshape(h * w, -1)[valid])
        cls[valid] = proba.argmax(1).astype(np.uint8)
        prob[:, valid] = np.rint(proba.T * 100).astype(np.uint8)
    return cls.reshape(h, w), prob.reshape(n_classes, h, w)


def _init(run_dir, manifest, image, groups, month, halo, nodata, n_classes, threads):
    _W.update(model=get_backend(manifest["backend"]).load(Path(run_dir), manifest["model_file"], n_threads=threads),
              ds=rasterio.open(image), groups=groups, month=month, halo=halo, nodata=nodata, n=n_classes)


def _work(win):
    c0, r0, w, h = win
    halo = _W["halo"]
    arr = read_padded(_W["ds"], r0 - halo, c0 - halo, h + 2 * halo, w + 2 * halo)
    cls, prob = predict_block(arr, _W["model"], _W["groups"], _W["month"], halo, _W["nodata"], _W["n"])
    return win, cls, prob


def predict_image(image: Path, cfg: Config, run: "Ref | str | Path", month: int | None = None,
                  window: tuple[int, int, int, int] | None = None, out_dir: "Ref | Path | str | None" = None,
                  workers: int | None = None, block: int = BLOCK, force: bool = False,
                  confidence: str | None = None, classes_only: bool = False, lags: "list[Path] | None" = None) -> Ref:
    """Classify ``image`` (a 7-band monthly composite). ``window`` = (col, row, width, height) in pixels.

    ``run`` is a run id or URI. Returns the class GeoTIFF ref (default ``predictions/<run_id>/single/``,
    or ``out_dir``); probabilities (and optionally confidence) are written beside it, unless
    ``classes_only`` is set, in which case only the class map is written. The class map is written last.
    """
    if confidence not in (None, "max", "margin"):
        raise ValueError(f"confidence must be None, 'max' or 'margin', not {confidence!r}")
    if classes_only and confidence:
        raise ValueError("classes_only cannot be combined with confidence (no probabilities are kept)")
    image, run = Path(image), resolve_run(run)
    month = month or infer_month(image)
    if month is None:
        raise ValueError(f"cannot infer the month from {image.name!r}; pass month explicitly")
    manifest = read_manifest(run)
    if lags:
        if manifest.get("kind") != "seasonal":
            raise ValueError("lag images given, but the run is not a seasonal model; omit the lags")
        from .seasonal_predict import predict_seasonal
        return predict_seasonal(image, list(lags), cfg, run, manifest, month=month, window=window, out_dir=out_dir,
                                workers=workers, block=block, force=force, confidence=confidence,
                                classes_only=classes_only)
    if manifest.get("kind") == "seasonal":
        raise ValueError("the run is a seasonal model: give the anchor's lag composites (--lags)")
    check_manifest(manifest, cfg)
    with rasterio.open(image) as src:
        if src.count != 7:
            raise ValueError(f"{image.name}: expected 7 bands, found {src.count}")
        H, W = src.height, src.width
        col, row, ww, wh = window or (0, 0, W, H)
        if not (0 <= col < W and 0 <= row < H and ww > 0 and wh > 0 and col + ww <= W and row + wh <= H):
            raise ValueError(f"window {window} is outside the image ({W} x {H})")
        profile = dict(driver="GTiff", dtype="uint8", height=wh, width=ww, crs=src.crs,
                       transform=window_transform(Window(col, row, ww, wh), src.transform),
                       nodata=cfg.classes.nodata, tiled=True, blockxsize=512, blockysize=512, compress="deflate")
    suffix = f"_win{col}_{row}_{ww}x{wh}" if window else ""
    out_dir = as_ref(out_dir) if out_dir else single_predictions_dir(run)
    out = out_dir / f"{image.stem}{suffix}_class.tif"
    prob_p, conf_p = out.sibling(out.name.replace("_class", "_proba")), out.sibling(out.name.replace("_class", "_confidence"))
    if out.exists() and (classes_only or prob_p.exists()) and (confidence is None or conf_p.exists()) and not force:
        log.info("%s: prediction exists, skipping", out.name)
        return out

    groups, halo, nodata = list(cfg.features.groups), required_halo(cfg.features.groups), cfg.classes.nodata
    n_classes = len(cfg.classes.names)
    wins = [(c, r, min(block, col + ww - c), min(block, row + wh - r))
            for r in range(row, row + wh, block) for c in range(col, col + ww, block)]
    workers = max(1, min(workers or max(1, min((os.cpu_count() or 2) - 2, 8)), len(wins)))
    log.info("%s month %02d: %d x %d px, %d blocks, %d workers", image.name, month, ww, wh, len(wins), workers)
    result = np.full((wh, ww), nodata, np.uint8)
    prob = None if classes_only else np.full((n_classes, wh, ww), nodata, np.uint8)

    def put(win, cls, p):
        c, r, w, h = win
        result[r - row:r - row + h, c - col:c - col + w] = cls
        if prob is not None:
            prob[:, r - row:r - row + h, c - col:c - col + w] = p

    with model_dir(run, manifest["model_file"]) as mdir:  # local folder the workers load the model from
        args = (str(mdir), manifest, str(image), groups, month, halo, nodata, n_classes, 0 if workers == 1 else 1)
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
    _write_cog(out, result, profile, COLORMAP)  # last: marks the prediction complete
    log.info("wrote %s", out)
    return out
