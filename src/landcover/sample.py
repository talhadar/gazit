"""Seeded, stratified per-class, per-tile pixel sampling into one Parquet table.

Per tile: candidates are labelled pixels (consensus label != nodata) with at least one valid
month. Up to ``per_class_per_tile`` pixels are drawn per class. Features come from the shared
``compute_features``, applied to the sampled pixels only (windows are read block by block).
"""
from __future__ import annotations

import hashlib
import json
import logging
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import Window

from .config import Config
from .features import GROUPS, QUALITY_NODATA, compute_features, feature_names, required_halo
from .predict import read_stack
from .storage import Ref, read_all
from .paths import (composite_path, hand_label_path, label_codes_path, label_path, sample_part_path,
                    sample_table_path)

log = logging.getLogger("landcover.sample")

BLOCK = 512
CBLOCK = 2048  # column block when a spatial halo is needed (bounds memory)
CODE_COLUMNS = ("worldcover_code", "esri_code")


def sample_key(cfg: Config) -> str:
    """Hash of the config sections that determine the sample table content."""
    keys = ("classes", "features", "sampling", "hand_labels", "agri_context") + (("seasonal",) if cfg.seasonal else ())
    payload = {k: cfg.model_dump(mode="json")[k] for k in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]


def _composite_refs(tile: str, year: int) -> list[Ref]:
    refs = [composite_path(tile, year, m) for m in range(1, 13)]
    missing = [r.name for r in refs if not r.exists()]
    if missing:
        raise FileNotFoundError(f"{tile}: missing composites {missing}; run `composite` first")
    return refs


def valid_month_count(paths: list[Path]) -> np.ndarray:
    """uint8 (H, W): months with quality < nodata."""
    count = None
    for p in paths:
        with rasterio.open(p) as ds:
            ok = ds.read(7) < QUALITY_NODATA
        count = ok.astype(np.uint8) if count is None else count + ok
    return count


def draw_samples(label: np.ndarray, valid_months: np.ndarray, classes: list[int], n: int,
                 seed: int, tile: str, hand: np.ndarray | None = None,
                 hand_share: float = 0.0) -> np.ndarray:
    """Flat pixel indices (sorted) drawn per class without replacement; reproducible per (seed, tile).

    Up to ``hand_share * n`` of each class quota is taken from hand-labelled pixels (``hand > 0``) so
    that rare, corrected cases (greenhouses, orchards) are represented; the rest is drawn from all
    remaining candidates.
    """
    rng = np.random.default_rng([seed, zlib.crc32(tile.encode())])
    usable = valid_months.ravel() > 0
    flat = label.ravel()
    picked = []
    for c in classes:
        cand = np.flatnonzero((flat == c) & usable)
        if len(cand) > n:
            chosen = np.empty(0, cand.dtype)
            if hand is not None and hand_share > 0:
                hc = cand[hand.ravel()[cand] > 0]
                chosen = rng.choice(hc, size=min(len(hc), int(n * hand_share)), replace=False)
                cand = np.setdiff1d(cand, chosen, assume_unique=True)
            rest = rng.choice(cand, size=n - len(chosen), replace=False)
            cand = np.concatenate([chosen, rest])
        log.info("%s: class %d -> %d samples", tile, c, len(cand))
        picked.append(cand)
    return np.sort(np.concatenate(picked)) if picked else np.empty(0, np.int64)


def _features_at_halo(paths: list[Path], rows: np.ndarray, cols: np.ndarray, groups: list[str]):
    """Like ``_features_at`` for groups that need spatial context.

    Point groups are computed on the sampled pixels only; spatial groups on a window padded by
    the halo (nodata beyond the tile edge, as in ``predict``), then read at the sampled pixels.
    """
    halo = required_halo(groups)
    names = feature_names(groups)
    point = [g for g in groups if GROUPS[g].halo == 0]
    spatial = [g for g in groups if GROUPS[g].halo > 0]
    out = np.full((len(rows), len(names)), np.nan, np.float32)
    with rasterio.open(paths[0]) as ds:
        h, w = ds.shape
    for r0 in range(0, h, BLOCK):
        for c0 in range(0, w, CBLOCK):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + BLOCK) & (cols >= c0) & (cols < c0 + CBLOCK))
            if not len(sel):
                continue
            win = Window(c0, r0, min(CBLOCK, w - c0), min(BLOCK, h - r0))
            stack = read_stack(paths, win, halo, (h, w))
            rr, cc = rows[sel] - r0 + halo, cols[sel] - c0 + halo
            feats: dict[str, np.ndarray] = {}
            pn, pf = compute_features(stack[:, :, rr, cc][..., None], point)
            feats.update({n: pf[:, 0, i] for i, n in enumerate(pn)})
            sn, sf = compute_features(stack, spatial)
            feats.update({n: sf[rr, cc, i] for i, n in enumerate(sn)})
            out[sel] = np.stack([feats[n] for n in names], axis=1)
    return names, out


def _features_at(paths: list[Path], rows: np.ndarray, cols: np.ndarray, groups: list[str]):
    """Features for pixels (rows sorted ascending), reading one window per row-block."""
    if required_halo(groups) > 0:
        return _features_at_halo(paths, rows, cols, groups)
    chunks, names = [], None
    with rasterio.Env():
        srcs = [rasterio.open(p) for p in paths]
        try:
            h, w = srcs[0].shape
            for r0 in range(0, h, BLOCK):
                sel = np.flatnonzero((rows >= r0) & (rows < r0 + BLOCK))
                if not len(sel):
                    continue
                win = Window(0, r0, w, min(BLOCK, h - r0))
                stack = np.stack([s.read(window=win) for s in srcs])  # (12, 7, bh, w)
                px = stack[:, :, rows[sel] - r0, cols[sel]][..., None]  # (12, 7, k, 1)
                names, f = compute_features(px, groups)
                chunks.append(f[:, 0, :])
        finally:
            for s in srcs:
                s.close()
    return names, np.concatenate(chunks) if chunks else np.zeros((0, 0), np.float32)


def sample_tile(tile: str, year: int, cfg: Config) -> Ref:
    """Write the per-tile sample part. Idempotent."""
    key = sample_key(cfg)
    out = sample_part_path(tile, year, key)
    if out.exists():
        log.info("%s: sample part exists, skipping", tile)
        return out
    refs = _composite_refs(tile, year)
    for p in (label_path(tile, year), label_codes_path(tile, year)):
        if not p.exists():
            raise FileNotFoundError(f"{tile}: {p.name} missing; run `labels` first")
    with label_path(tile, year).read() as lp, rasterio.open(lp) as ds:
        label = ds.read(1)
    classes = sorted(cfg.classes.names)
    hand_ref = hand_label_path(tile, year)
    if hand_ref.exists():
        with hand_ref.read() as hp, rasterio.open(hp) as ds:
            hand = ds.read(1)
    else:  # labels built before hand-label support
        hand = np.zeros(label.shape, np.int32)
    with read_all(refs) as paths:
        idx = draw_samples(label, valid_month_count(paths), classes, cfg.sampling.per_class_per_tile,
                           cfg.sampling.seed, tile, hand, cfg.sampling.hand_label_share)
        w = label.shape[1]
        rows, cols = idx // w, idx % w
        with label_codes_path(tile, year).read() as cp, rasterio.open(cp) as ds:
            codes = ds.read()[:, rows, cols]
        names, feats = _features_at(paths, rows, cols, cfg.features.groups)

    table = {"tile": pa.array([tile] * len(idx), pa.string()),
             "row": pa.array(rows, pa.int32()), "col": pa.array(cols, pa.int32()),
             "worldcover_code": pa.array(codes[0], pa.uint8()),
             "esri_code": pa.array(codes[1], pa.uint8()),
             # id of the hand-labelled polygon that set the label; 0 = weak label only.
             "hand_label_id": pa.array(hand[rows, cols].astype(np.int32)),
             "label": pa.array(label[rows, cols], pa.uint8())}
    for i, n in enumerate(names):
        table[n] = pa.array(feats[:, i], pa.float32(), from_pandas=False)
    with out.write() as tmp:
        pq.write_table(pa.table(table), tmp, compression="zstd")
    log.info("%s: wrote %d samples", tile, len(idx))
    return out


def build_sample_table(tiles: list[str], year: int, cfg: Config) -> Ref:
    """Sample every tile, then merge the parts into the single table (rebuilt each run)."""
    parts = [sample_tile(t, year, cfg) for t in tiles]
    out = sample_table_path(year, sample_key(cfg))
    with read_all(parts) as paths:
        table = pa.concat_tables([pq.read_table(p) for p in paths])
    with out.write() as tmp:
        pq.write_table(table, tmp, compression="zstd")
    log.info("sample table: %s (%d rows, %d tiles)", out, table.num_rows, len(tiles))
    return out
