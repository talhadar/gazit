"""Sample pixels from single monthly composites into one Parquet table (a ``month`` column marks the image).

Per tile and month, ``per_class_per_tile // 12`` pixels per class are drawn (so the table is the same
size as v1's), labelled with the tile's annual consensus label. Features are computed from a
(2*halo+1)^2 patch around each sampled pixel only.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import Window

from landcover.config import Config
from landcover.paths import composite_path, hand_label_path, label_codes_path, label_path
from landcover.sample import draw_samples, sample_key
from landcover.storage import Ref, read_all

from .features import QUALITY_NODATA, compute_patches, required_halo, single_image_names, temporal_features
from .paths import sample_part_path, sample_table_path
from .raster import read_padded

log = logging.getLogger("landcover_v2.sample")

BLOCK = 512
MONTHS = range(1, 13)
CHUNK = 1500   # patches per compute_patches call (a 41x41 patch of 7 bands x float32 indices adds up)


def patch_features(path: Path, rows: np.ndarray, cols: np.ndarray, month: int, groups: list[str]):
    """Single-image features of one composite at the given pixels (any order). ``single_temporal`` is not
    included here: it needs all 12 composites (``temporal_at_pixels``)."""
    halo = required_halo(groups)
    names = single_image_names(groups)
    out = np.empty((len(rows), len(names)), np.float32)
    offs = np.arange(-halo, halo + 1)
    with rasterio.open(path) as ds:
        H, W = ds.height, ds.width
        for r0 in range(0, H, BLOCK):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + BLOCK))
            if not len(sel):
                continue
            bh = min(BLOCK, H - r0)
            arr = read_padded(ds, r0 - halo, -halo, bh + 2 * halo, W + 2 * halo)
            R = (rows[sel] - r0 + halo)[:, None, None] + offs[None, :, None]
            C = (cols[sel] + halo)[:, None, None] + offs[None, None, :]
            for k in range(0, len(sel), CHUNK):
                out[sel[k:k + CHUNK]] = compute_patches(arr[:, R[k:k + CHUNK], C[k:k + CHUNK]], month, groups)[1]
    return names, out


def temporal_at_pixels(paths: dict[int, Path], rows: np.ndarray, cols: np.ndarray):
    """Per-pixel temporal statistics (``temporal_features``) over the 12 composites at the given pixels."""
    months = sorted(paths)
    out = None
    handles = [rasterio.open(paths[m]) for m in months]
    try:
        H = handles[0].height
        names = None
        for r0 in range(0, H, BLOCK):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + BLOCK))
            if not len(sel):
                continue
            bh = min(BLOCK, H - r0)
            rr, cc = rows[sel] - r0, cols[sel]
            stack = np.stack([ds.read(window=Window(0, r0, ds.width, bh))[:, rr, cc] for ds in handles])  # (12, 7, k)
            names, f = temporal_features(stack)
            if out is None:
                out = np.empty((len(rows), len(names)), np.float32)
            out[sel] = f
    finally:
        for ds in handles:
            ds.close()
    return names, out


def sample_tile(tile: str, year: int, cfg: Config) -> Ref:
    key = sample_key(cfg)
    out = sample_part_path(tile, year, key)
    if out.exists():
        log.info("%s: sample part exists, skipping", tile)
        return out
    refs = {m: composite_path(tile, year, m) for m in MONTHS}
    missing = [p.name for p in refs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{tile}: missing composites {missing}; run `composite` first")
    for p in (label_path(tile, year), label_codes_path(tile, year)):
        if not p.exists():
            raise FileNotFoundError(f"{tile}: {p.name} missing; run `labels` first")
    with read_all(list(refs.values())) as local:
        return _write_part(tile, year, cfg, out, dict(zip(refs, local)))


def _write_part(tile: str, year: int, cfg: Config, out: Ref, paths: dict[int, Path]) -> Ref:
    with label_path(tile, year).read() as lp, rasterio.open(lp) as ds:
        label = ds.read(1)
    with label_codes_path(tile, year).read() as cp, rasterio.open(cp) as ds:
        codes_all = ds.read()
    hand_p = hand_label_path(tile, year)
    if hand_p.exists():
        with hand_p.read() as hp, rasterio.open(hp) as ds:
            hand = ds.read(1)
    else:
        hand = np.zeros(label.shape, np.int32)
    classes = sorted(cfg.classes.names)
    n_month = max(1, cfg.sampling.per_class_per_tile // len(MONTHS))
    w = label.shape[1]
    groups = list(cfg.features.groups)

    parts, names = [], None
    for m in MONTHS:
        with rasterio.open(paths[m]) as ds:
            usable = (ds.read(7) < QUALITY_NODATA).astype(np.uint8)
        idx = draw_samples(label, usable, classes, n_month, cfg.sampling.seed, f"{tile}:{m}", hand,
                           cfg.sampling.hand_label_share)
        rows, cols = idx // w, idx % w
        names, feats = patch_features(paths[m], rows, cols, m, groups)
        parts.append({"month": np.full(len(idx), m, np.uint8), "row": rows.astype(np.int32),
                      "col": cols.astype(np.int32), "worldcover_code": codes_all[0][rows, cols],
                      "esri_code": codes_all[1][rows, cols], "hand_label_id": hand[rows, cols].astype(np.int32),
                      "label": label[rows, cols], "feats": feats})
        log.info("%s month %02d: %d samples", tile, m, len(idx))

    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    n = len(cat("row"))
    feats = np.concatenate([p["feats"] for p in parts])
    table = {"tile": pa.array([tile] * n, pa.string()), "month": pa.array(cat("month"), pa.uint8()),
             "row": pa.array(cat("row"), pa.int32()), "col": pa.array(cat("col"), pa.int32()),
             "worldcover_code": pa.array(cat("worldcover_code"), pa.uint8()),
             "esri_code": pa.array(cat("esri_code"), pa.uint8()),
             "hand_label_id": pa.array(cat("hand_label_id"), pa.int32()),
             "label": pa.array(cat("label"), pa.uint8())}
    for i, nm in enumerate(names):
        table[nm] = pa.array(feats[:, i], pa.float32(), from_pandas=False)
    with out.write() as tmp:
        pq.write_table(pa.table(table), tmp, compression="zstd")
    log.info("%s: wrote %d samples", tile, n)
    return out


def build_sample_table(tiles: list[str], year: int, cfg: Config) -> Ref:
    parts = [sample_tile(t, year, cfg) for t in tiles]
    out = sample_table_path(year, sample_key(cfg))
    with read_all(parts) as local:
        table = pa.concat_tables([pq.read_table(p) for p in local])
    with out.write() as tmp:
        pq.write_table(table, tmp, compression="zstd")
    log.info("sample table: %s (%d rows, %d tiles)", out, table.num_rows, len(tiles))
    return out
