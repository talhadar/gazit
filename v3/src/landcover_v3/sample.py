"""Seeded, class-balanced sampling of training pixels, spread over the window's months.

Per training tile and class, ``per_class_per_tile`` pixels are drawn, split evenly over the months (the remainder goes
to the first months). Each month draws fresh pixels (never one already drawn for the tile) from that month's labels
(static OSM labels with the water overlay): unlabelled and partially covered boundary pixels and pixels whose anchor
composite is invalid are not candidates. A class with fewer than ``min_class_pixels`` pixels in the tile contributes
nothing; a month with too few candidates contributes all it has. The rows (``rows.parquet``) are reused by every
mode; each mode's features live in their own file (``single.parquet``, ``seasonal.parquet``, ``yearly.parquet``; a month's lags and 12-month stack wrap cyclically inside the window). The set is keyed by everything that
determines its rows, including the label fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import logging
import zlib
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio

from .config import Config
from contextlib import ExitStack

from .features import LAGS, QUALITY_NODATA, cyclic_lags, cyclic_year, feature_names
from .paths import composite_path, composite_water_path, label_meta_path, sample_dir, sample_part_path
from .report import CLASS_NAMES, sampleable_classes, tile_class_counts
from .storage import Ref
from .tileio import seasonal_features_at, yearly_features_at
from .water import monthly_labels

log = logging.getLogger("landcover_v3.sample")

STORED = [*feature_names("seasonal"), *feature_names("yearly")[len(feature_names("single")):]]   # columns of a part
ID_COLUMNS = ("tile", "year", "month", "row", "col", "label")
ROWS_FILE = "rows.parquet"


def label_fingerprint_of(tiles: list[str]) -> str:
    """The fingerprint of the tiles' built label rasters; they must all agree."""
    fps = {}
    for t in tiles:
        ref = label_meta_path(t)
        if not ref.exists():
            raise FileNotFoundError(f"{t}: no label raster; run `labels build` first")
        fps[t] = ref.read_json()["fingerprint"]
    if len(set(fps.values())) > 1:
        raise ValueError(f"label rasters were built with different fingerprints: {fps}")
    return next(iter(fps.values()))


def sample_key(cfg: Config, tiles: list[str], fingerprint: str) -> str:
    payload = {"seed": cfg.sampling.seed, "n": cfg.sampling.per_class_per_tile, "tiles": sorted(tiles),
               "months": cfg.window.months(), "min_class_pixels": cfg.labels.min_class_pixels,
               "labels": fingerprint, "features": feature_names("single"),
               "seasonal_features": feature_names("seasonal"), "yearly_features": feature_names("yearly")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def month_quotas(n: int, months: int) -> list[int]:
    """Split ``n`` over ``months`` as evenly as possible; the remainder goes to the first months."""
    return [n // months + (1 if i < n % months else 0) for i in range(months)]


def draw_month(label: np.ndarray, valid: np.ndarray, taken: np.ndarray, classes: list[int],
               quota: "int | dict[int, int]", rng: np.random.Generator) -> list[tuple[int, np.ndarray]]:
    """Per class, ``quota`` fresh flat pixel indices (all there are if fewer); marks them in ``taken``.
    ``quota`` is one number for every class or one per class."""
    flat, ok = label.ravel(), (valid & ~taken.reshape(valid.shape)).ravel()
    out = []
    for c in classes:
        q = quota[c] if isinstance(quota, dict) else quota
        cand = np.flatnonzero((flat == c) & ok)
        idx = cand if len(cand) <= q else rng.choice(cand, size=q, replace=False)
        taken[idx] = True
        out.append((c, np.sort(idx)))
    return out


def _tile_months(cfg: Config, tile: str) -> list[tuple[int, int]]:
    have = [(y, m) for y, m in cfg.window.months()
            if composite_path(tile, y, m).exists() and composite_water_path(tile, y, m).exists()]
    if not have:
        raise FileNotFoundError(f"{tile}: no composites with water sidecars in the window; run `composites build`")
    return have


def sample_tile(cfg: Config, tile: str, key: str) -> Ref:
    """Write the tile's sample part (rows + single features); a no-op if it exists."""
    out = sample_part_path(key, tile)
    if out.exists():
        return out
    classes = [c for c, name in CLASS_NAMES.items()
               if name in sampleable_classes(tile_class_counts(cfg, tile), cfg.labels.min_class_pixels)]
    months = _tile_months(cfg, tile)
    quotas = month_quotas(cfg.sampling.per_class_per_tile, len(months))
    taken = None
    parts = []
    owed = dict.fromkeys(classes, 0)      # a month short of its quota passes the rest on to the later months
    for (y, m), quota in zip(months, quotas):
        label = monthly_labels(cfg, tile, y, m)
        lag_months = cyclic_lags(cfg.window.months(), (y, m))
        with ExitStack() as stack:
            cp = stack.enter_context(composite_path(tile, y, m).read())
            lag_paths = {k: stack.enter_context(composite_path(tile, *lag_months[k]).read())
                         if lag_months[k] in months else None for k in LAGS}
            with rasterio.open(cp) as ds:
                valid = ds.read(7) < QUALITY_NODATA
            if taken is None:
                taken = np.zeros(label.size, bool)
            rng = np.random.default_rng([cfg.sampling.seed, zlib.crc32(tile.encode()), y * 12 + m])
            drawn = draw_month(label, valid, taken, classes, {c: quota + owed[c] for c in classes}, rng)
            for c, d in drawn:
                owed[c] += quota - len(d)
            idx = np.concatenate([d for _, d in drawn]) if drawn else np.empty(0, np.int64)
            rows, cols = idx // label.shape[1], idx % label.shape[1]
            year = cyclic_year(cfg.window.months(), (y, m))
            year_paths = [stack.enter_context(composite_path(tile, *c).read()) if c in months else None for c in year]
            _, seasonal = seasonal_features_at(cp, lag_paths, rows, cols, m)
            _, yearly = yearly_features_at(cp, year_paths, [c[1] for c in year], rows, cols, m)
            feats = np.concatenate([seasonal, yearly[:, len(feature_names("single")):]], axis=1)
        parts.append({"tile": np.full(len(idx), tile), "year": np.full(len(idx), y, np.int16),
                      "month": np.full(len(idx), m, np.int8), "row": rows.astype(np.int32),
                      "col": cols.astype(np.int32), "label": label.ravel()[idx].astype(np.uint8), "feats": feats})
        log.info("%s %d-%02d: %d samples", tile, y, m, len(idx))
    cols_ = {k: np.concatenate([p[k] for p in parts]) for k in ID_COLUMNS}
    feats = np.concatenate([p["feats"] for p in parts])
    table = {k: pa.array(v) for k, v in cols_.items()}
    table.update({n: pa.array(feats[:, j]) for j, n in enumerate(STORED)})
    with out.write() as tmp:
        pq.write_table(pa.table(table), tmp, compression="zstd")
    return out


def build_samples(cfg: Config, tiles: list[str] | None = None, force: bool = False) -> Ref:
    """Sample the training tiles and merge the parts into the sample set; returns its folder."""
    tiles = tiles or cfg.tiles.train
    bad = [t for t in tiles if t not in cfg.tiles.train]
    if bad:
        raise ValueError(f"only training tiles can be sampled, not {bad}")
    fp = label_fingerprint_of(tiles)
    key = sample_key(cfg, tiles, fp)
    folder = sample_dir(key)
    if (folder / "manifest.json").exists() and not force:
        return folder
    tile_parts = []
    for t in tiles:
        part = sample_part_path(key, t)
        if force and part.exists():
            part.delete()
        tile_parts.append(sample_tile(cfg, t, key))
    tables = []
    for part in tile_parts:
        with part.read() as p:
            tables.append(pq.read_table(p))
    table = pa.concat_tables(tables)
    single_names, seasonal_names, yearly_names = (feature_names(m) for m in ("single", "seasonal", "yearly"))
    with (folder / ROWS_FILE).write() as tmp:
        pq.write_table(table.select(list(ID_COLUMNS)), tmp, compression="zstd")
    with (folder / "single.parquet").write() as tmp:
        pq.write_table(table.select(single_names), tmp, compression="zstd")
    with (folder / "seasonal.parquet").write() as tmp:
        pq.write_table(table.select(seasonal_names), tmp, compression="zstd")
    with (folder / "yearly.parquet").write() as tmp:
        pq.write_table(table.select(yearly_names), tmp, compression="zstd")
    labels = table["label"].to_numpy()
    (folder / "manifest.json").write_json({
        "key": key, "seed": cfg.sampling.seed, "per_class_per_tile": cfg.sampling.per_class_per_tile,
        "tiles": tiles, "months": [f"{y}-{m:02d}" for y, m in cfg.window.months()],
        "label_fingerprint": fp, "n_rows": int(table.num_rows),
        "class_counts": {CLASS_NAMES[c]: int((labels == c).sum()) for c in CLASS_NAMES},
        "features": {"single": single_names, "seasonal": seasonal_names, "yearly": yearly_names}, "config_hash": cfg.hash(),
        "created": datetime.now(timezone.utc).isoformat()}, indent=2)
    for t in tiles:
        sample_part_path(key, t).delete()
    log.info("sample set %s: %d rows", key, table.num_rows)
    return folder
