"""Windowed, parallel inference over a full MGRS tile -> uint8 class COG.

Each worker loads the model single-threaded, reads one window from all 12 monthly composites
(plus the feature halo), runs the shared ``compute_features`` and predicts. Pixels with no
valid month are written as nodata. Class codes: see ``cfg.classes`` (extensible; do not
hardcode "3 = everything else").
"""
from __future__ import annotations

import logging
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.windows import Window

from .backends import get_backend
from .config import Config
from .features import QUALITY_NODATA, compute_features, feature_names, required_halo
from .storage import Ref, read_all
from .paths import composite_path, confidence_path, prediction_path, probability_path, storage
from .runs import model_dir, read_manifest, resolve_run, run_id

log = logging.getLogger("landcover.predict")

BLOCK = 2048
COLORMAP = {0: (31, 120, 180, 255), 1: (80, 175, 70, 255), 2: (215, 48, 39, 255),
            3: (222, 203, 160, 255), 255: (0, 0, 0, 0)}


def load_manifest(run: "Ref | str | Path") -> dict:
    return read_manifest(resolve_run(run))


def check_compatibility(manifest: dict, cfg: Config) -> None:
    """Abort before any processing if the configured features differ from the trained model's."""
    expected = feature_names(cfg.features.groups)
    if manifest["features"] != expected:
        diff = sorted(set(manifest["features"]) ^ set(expected))
        raise ValueError(f"features do not match model manifest (order or names differ; e.g. {diff[:3]})")
    if {int(k) for k in manifest["classes"]} != set(cfg.classes.names):
        raise ValueError("class mapping does not match model manifest")


def window_months(year: int, month: int | None) -> list[tuple[int, int]]:
    """(year, month) of the 12 composites in calendar order (index 0 = January ... 11 = December).

    ``month=None``: calendar year ``year``. ``month=M``: the 12 months ending at M of ``year``, i.e.
    calendar month m comes from ``year`` if m <= M, else from ``year - 1``. Keeping calendar order is
    what the seasonal / month-of-max features of the trained model expect.
    """
    if month is None:
        return [(year, m) for m in range(1, 13)]
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1-12, not {month}")
    return [(year if m <= month else year - 1, m) for m in range(1, 13)]


def _composite_refs(tile: str, year: int, month: int | None = None) -> list[Ref]:
    refs = [composite_path(tile, y, m) for y, m in window_months(year, month)]
    missing = [r.name for r in refs if not r.exists()]
    if missing:
        raise FileNotFoundError(f"{tile}: missing composites {missing}; run `composite` first")
    return refs


def _check_composites(paths: list[Path]) -> tuple[int, int]:
    shapes = set()
    for p in paths:
        with rasterio.open(p) as ds:
            if ds.count != 7:
                raise ValueError(f"{p.name}: expected 7 bands, found {ds.count}")
            shapes.add((ds.height, ds.width))
    if len(shapes) != 1:
        raise ValueError(f"composites differ in shape: {sorted(shapes)}")
    return shapes.pop()


def read_stack(paths: list[Path], win: Window, halo: int, shape: tuple[int, int]) -> np.ndarray:
    """(12, 7, h + 2halo, w + 2halo) int16; the area beyond the tile edge is nodata."""
    H, W = shape
    r0, c0 = int(win.row_off) - halo, int(win.col_off) - halo
    h, w = int(win.height) + 2 * halo, int(win.width) + 2 * halo
    r1, c1 = r0 + h, c0 + w
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r1, H), min(c1, W)
    out = np.zeros((12, 7, h, w), np.int16)
    out[:, 6] = QUALITY_NODATA
    for i, p in enumerate(paths):
        with rasterio.open(p) as ds:
            out[i, :, rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = ds.read(
                window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
    return out


def predict_stack(stack: np.ndarray, model, groups: list[str], halo: int, nodata: int,
                  n_classes: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(12, 7, h, w) with halo -> (uint8 (h, w) class codes, uint8 (n_classes, h, w) probabilities 0-100).

    Pixels with no valid month get ``nodata`` in every output band.
    """
    _, feats = compute_features(stack, groups)
    if halo:
        feats = feats[halo:-halo, halo:-halo]
        stack = stack[:, :, halo:-halo, halo:-halo]
    h, w = feats.shape[:2]
    valid = (stack[:, 6] < QUALITY_NODATA).any(axis=0).ravel()
    cls = np.full(h * w, nodata, np.uint8)
    prob = np.full((n_classes, h * w), nodata, np.uint8)
    if valid.any():
        proba = model.predict_proba(feats.reshape(h * w, -1)[valid])
        cls[valid] = proba.argmax(1).astype(np.uint8)
        prob[:, valid] = np.rint(proba.T * 100).astype(np.uint8)
    return cls.reshape(h, w), prob.reshape(n_classes, h, w)


def confidence_from_proba(prob: np.ndarray, kind: str, nodata: int) -> np.ndarray:
    """(n, h, w) uint8 probabilities -> uint8 (h, w): 'max' probability or top-two 'margin'."""
    valid = prob[0] != nodata
    top = np.sort(np.where(prob == nodata, 0, prob), axis=0)
    conf = top[-1] if kind == "max" else top[-1] - top[-2]
    return np.where(valid, conf, nodata).astype(np.uint8)


_W: dict = {}


def _block_file(block_dir: Path, win: tuple[int, int, int, int]) -> Path:
    return block_dir / f"r{win[1]}_c{win[0]}.npz"


def _init_worker(run_dir, manifest, paths, groups, halo, nodata, shape, n_classes, block_dir):
    backend = get_backend(manifest["backend"])
    _W.update(model=backend.load(Path(run_dir), manifest["model_file"], n_threads=1), paths=paths,
              groups=groups, halo=halo, nodata=nodata, shape=shape, n_classes=n_classes,
              block_dir=Path(block_dir))


def _work(win: tuple[int, int, int, int]):
    """Predict one block and persist it atomically, so a killed run can resume."""
    stack = read_stack(_W["paths"], Window(*win), _W["halo"], _W["shape"])
    cls, prob = predict_stack(stack, _W["model"], _W["groups"], _W["halo"], _W["nodata"], _W["n_classes"])
    f = _block_file(_W["block_dir"], win)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, cls=cls, prob=prob)
    os.replace(tmp, f)
    return win


def _write_cog(path: "Path | Ref", arr: np.ndarray, profile: dict, colormap: dict | None = None) -> None:
    """Write a COG to a local path, or (for a Ref) through its write context."""
    if isinstance(path, Ref):
        with path.write() as p:
            _write_cog(p, arr, profile, colormap)
        return
    arr = arr if arr.ndim == 3 else arr[None]
    profile = dict(profile, count=arr.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.tif")
    with rasterio.open(tmp, "w", **profile) as dst:
        if colormap:  # must precede pixel data: it sets PhotometricInterpretation=palette
            dst.write_colormap(1, colormap)
        dst.write(arr)
    rio_copy(tmp, path, driver="COG", compress="deflate")
    tmp.unlink()


def predict_tile(tile: str, year: int, cfg: Config, run: "Ref | str | Path", workers: int | None = None,
                 block: int = BLOCK, force: bool = False, confidence: str | None = None,
                 month: int | None = None) -> Ref:
    """Predict a full tile. Writes class, probability (and optional confidence) COGs to
    ``predictions/<run_id>/``. ``run`` is a run id or URI.

    ``month``: None predicts calendar year ``year``; M predicts the map for month M of ``year`` from the
    12 composites ending at that month (earlier-year composites fill the months after M).

    ``confidence``: None (skip), "max" (top probability) or "margin" (top-two difference).
    Finished blocks are cached in the local cache area so an interrupted run resumes. The class map
    is written last: its presence means the set is complete.
    """
    if confidence not in (None, "max", "margin"):
        raise ValueError(f"confidence must be None, 'max' or 'margin', not {confidence!r}")
    run = resolve_run(run)
    rid = run_id(run)
    out_path = prediction_path(rid, tile, year, month)
    prob_path, conf_path = probability_path(rid, tile, year, month), confidence_path(rid, tile, year, month)
    done = out_path.exists() and prob_path.exists() and (confidence is None or conf_path.exists())
    if done and not force:
        log.info("%s: prediction exists, skipping", tile)
        return out_path
    manifest = read_manifest(run)
    check_compatibility(manifest, cfg)
    # the parent hands workers cached local paths: one revalidation per composite / model per stage
    with read_all(_composite_refs(tile, year, month)) as paths, model_dir(run, manifest["model_file"]) as mdir:
        return _predict_blocks(tile, cfg, mdir, manifest, paths, out_path, prob_path, conf_path,
                               workers, block, force, confidence, rid)


def _predict_blocks(tile, cfg, run_dir, manifest, paths, out_path, prob_path, conf_path,
                    workers, block, force, confidence, rid) -> Ref:
    shape = _check_composites(paths)
    H, W = shape
    groups, halo, nodata = list(cfg.features.groups), required_halo(cfg.features.groups), cfg.classes.nodata
    n_classes = len(cfg.classes.names)
    block_dir = storage().resolved_cache_root / "blocks" / rid / f"{tile}_{out_path.name.split('_')[1]}_b{block}"
    if force and block_dir.exists():
        shutil.rmtree(block_dir)
    block_dir.mkdir(parents=True, exist_ok=True)
    wins = [(c, r, min(block, W - c), min(block, H - r))
            for r in range(0, H, block) for c in range(0, W, block)]
    todo = [w for w in wins if not _block_file(block_dir, w).exists()]
    workers = workers or max(1, min((os.cpu_count() or 2) - 2, 8))
    log.info("%s: %d blocks of %d px (%d already done), %d workers",
             tile, len(wins), block, len(wins) - len(todo), workers)

    if todo:
        with ProcessPoolExecutor(workers, initializer=_init_worker,
                                 initargs=(str(run_dir), manifest, paths, groups, halo, nodata, shape,
                                           n_classes, str(block_dir))) as ex:
            for i, _ in enumerate(ex.map(_work, todo), 1):
                log.info("%s: block %d/%d done", tile, i, len(todo))

    result = np.full(shape, nodata, np.uint8)
    prob = np.full((n_classes, *shape), nodata, np.uint8)
    for win in wins:
        c, r, w, h = win
        with np.load(_block_file(block_dir, win)) as z:
            result[r:r + h, c:c + w] = z["cls"]
            prob[:, r:r + h, c:c + w] = z["prob"]

    with rasterio.open(paths[0]) as src:
        profile = dict(driver="GTiff", dtype="uint8", height=H, width=W, crs=src.crs,
                       transform=src.transform, nodata=nodata, tiled=True, blockxsize=512,
                       blockysize=512, compress="deflate")
    _write_cog(prob_path, prob, profile)
    if confidence:
        _write_cog(conf_path, confidence_from_proba(prob, confidence, nodata), profile)
    _write_cog(out_path, result, profile, COLORMAP)  # last: marks the prediction complete
    shutil.rmtree(block_dir)
    log.info("%s: wrote %s", tile, out_path)
    return out_path
