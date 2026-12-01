"""Sample pixels for the seasonal model: each training tile contributes only its 4 phase composites (months three
apart, ``seasonal.PHASE_MONTHS``), each taking a turn as the anchor with the others as its lags (wrapping within
the year). The per-class quota of a tile is split evenly over its 4 anchors."""
from __future__ import annotations

import logging
import zlib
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

from . import seasonal
from .features import QUALITY_NODATA
from .paths import sample_part_path, sample_table_path
from .sample import BLOCK, patch_features

log = logging.getLogger("landcover_v2.seasonal_sample")


def read_points(path: Path, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """(7, k) values of a composite at the given pixels (any order)."""
    out = np.empty((7, len(rows)), np.int16)
    with rasterio.open(path) as ds:
        for r0 in range(0, ds.height, BLOCK):
            sel = np.flatnonzero((rows >= r0) & (rows < r0 + BLOCK))
            if len(sel):
                bh = min(BLOCK, ds.height - r0)
                out[:, sel] = ds.read(window=Window(0, r0, ds.width, bh))[:, rows[sel] - r0, cols[sel]]
    return out


def drop_lags(lags: list[np.ndarray], share: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Blank (mark invalid) ONE randomly chosen lag in a random ``share`` of the samples; each lag is (7, k)."""
    k = lags[0].shape[1]
    hit = rng.random(k) < share
    which = rng.integers(len(lags), size=k)
    out = []
    for i, lag in enumerate(lags):
        lag = lag.copy()
        lag[6, hit & (which == i)] = QUALITY_NODATA
        out.append(lag)
    return out


def seasonal_patch_features(paths: dict[int, Path], month: int, rows: np.ndarray, cols: np.ndarray, cfg: Config,
                            rng: np.random.Generator | None = None):
    """Seasonal features of anchor ``month`` at the pixels; ``paths`` maps calendar month -> composite and must
    hold the anchor and its lag months. With ``rng`` a ``lag_dropout`` share of the pixels loses one lag."""
    offsets, groups = cfg.seasonal.lag_offsets, list(cfg.features.groups)
    a_groups, _ = seasonal.split_groups(groups)
    _, a_feats = patch_features(paths[month], rows, cols, month, a_groups)
    lags = [read_points(paths[seasonal.lag_month(month, k)], rows, cols) for k in offsets]
    anchor = read_points(paths[month], rows, cols)
    if rng is not None and cfg.seasonal.lag_dropout > 0:
        lags = drop_lags(lags, cfg.seasonal.lag_dropout, rng)
    extra = seasonal._extra(anchor, lags, seasonal.split_groups(groups)[1])
    return seasonal.seasonal_feature_names(groups, offsets), np.concatenate([a_feats, extra], axis=1)


def sample_tile(tile: str, year: int, cfg: Config) -> Ref:
    if cfg.seasonal is None:
        raise ValueError("config has no `seasonal` section")
    phases = seasonal.assign_phases(cfg.tiles.train, cfg.seasonal.phase_seed)
    if tile not in phases:
        raise ValueError(f"{tile} is not a training tile of the config; the month sets cover the training tiles only")
    months = seasonal.phase_months(phases[tile])
    out = sample_part_path(tile, year, sample_key(cfg))
    if out.exists():
        log.info("%s: sample part exists, skipping", tile)
        return out
    refs = {m: composite_path(tile, year, m) for m in months}
    missing = [p.name for p in refs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{tile}: missing composites {missing}")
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
    n_anchor = max(1, cfg.sampling.per_class_per_tile // len(paths))
    w = label.shape[1]
    parts, names = [], None
    for m in sorted(paths):
        with rasterio.open(paths[m]) as ds:
            usable = (ds.read(7) < QUALITY_NODATA).astype(np.uint8)
        idx = draw_samples(label, usable, classes, n_anchor, cfg.sampling.seed, f"{tile}:{m}", hand,
                           cfg.sampling.hand_label_share)
        rows, cols = idx // w, idx % w
        rng = np.random.default_rng([cfg.sampling.seed, cfg.seasonal.phase_seed, zlib.crc32(f"{tile}:{m}".encode())])
        names, feats = seasonal_patch_features(paths, m, rows, cols, cfg, rng)
        parts.append({"month": np.full(len(idx), m, np.uint8), "row": rows.astype(np.int32),
                      "col": cols.astype(np.int32), "worldcover_code": codes_all[0][rows, cols],
                      "esri_code": codes_all[1][rows, cols], "hand_label_id": hand[rows, cols].astype(np.int32),
                      "label": label[rows, cols], "feats": feats})
        log.info("%s anchor %02d: %d samples", tile, m, len(idx))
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
