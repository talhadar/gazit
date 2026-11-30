"""Stage-2 sampling: balanced building / other-human-made pixels from every monthly composite.

Candidates are pixels that (a) both WorldCover and Esri 2021 map to ``human_made`` (so post-2021
construction on open land is excluded), (b) carry a building / other label from Overture, and (c) for building
labels, do not look like bare soil in that month's image. The table has the same identifying columns as the
stage-1 table, plus the continuous footprint fraction and the binary label (1 building, 0 other human-made).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio

from landcover.config import Config
from landcover.features import QUALITY_NODATA, _norm_diff
from landcover.labels import source_mapping
from landcover.paths import composite_path, label_codes_path
from landcover.storage import Ref, read_all
from landcover.sample import draw_samples

from .builtup_config import BareSoil, BuiltupConfig
from .builtup_labels import BUILDING, OTHER, UNLABELLED
from .paths import (builtup_fraction_path, builtup_label_path, builtup_sample_part_path,
                    builtup_sample_table_path)
from .sample import MONTHS, patch_features, temporal_at_pixels

log = logging.getLogger("landcover_v2.builtup_sample")

BLOCK = 512
HUMAN_MADE = "human_made"


def sample_key(bcfg: BuiltupConfig, cfg: Config) -> str:
    """Hash of everything that shapes the table: stage-2 settings plus the stage-1 class mapping."""
    classes = json.dumps(cfg.classes.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(f"{bcfg.sample_fingerprint()}|{classes}".encode()).hexdigest()[:8]


def eligible_mask(codes: np.ndarray, cfg: Config) -> np.ndarray:
    """bool (H, W): WorldCover AND Esri both map to human_made. ``codes`` is (2, H, W) original codes
    (band 1 WorldCover, band 2 Esri), as in the stage-1 ``label_codes`` raster."""
    by_name = {v: k for k, v in cfg.classes.names.items()}
    hm = by_name[HUMAN_MADE]
    ok = np.ones(codes.shape[1:], bool)
    for band, src in enumerate(("worldcover", "esri")):
        lut = np.zeros(256, bool)
        for code, cls in source_mapping(cfg, src).items():
            lut[code] = cls == hm
        ok &= lut[codes[band]]
    return ok


def bare_soil_like(bands: np.ndarray, rule: BareSoil) -> np.ndarray:
    """bool: NDVI <= ndvi_max and NDBI <= ndbi_max. ``bands`` is (>=5, ...) B02, B03, B04, B08, B11 (any int/float).
    Pixels with an undefined index (zero denominator) are not bare-soil-like."""
    b = bands.astype(np.float32)
    ndvi, ndbi = _norm_diff(b[3], b[2]), _norm_diff(b[4], b[3])
    with np.errstate(invalid="ignore"):
        return (ndvi <= rule.ndvi_max) & (ndbi <= rule.ndbi_max)


def stage2_label(label3: np.ndarray, eligible: np.ndarray, bare: np.ndarray | None) -> np.ndarray:
    """Training label: the 3-state label where eligible, with building labels dropped on bare-soil-like pixels."""
    out = np.where(eligible, label3, UNLABELLED).astype(np.uint8)
    if bare is not None:
        out[(out == BUILDING) & bare] = UNLABELLED
    return out


def _month_masks(path: Path, rule: BareSoil | None) -> tuple[np.ndarray, np.ndarray | None]:
    """(usable, bare-soil-like) for one composite, read block by block. ``bare`` is None when the filter is off."""
    with rasterio.open(path) as ds:
        H, W = ds.shape
        usable = np.zeros((H, W), np.uint8)
        bare = np.zeros((H, W), bool) if rule is not None else None
        for r0 in range(0, H, BLOCK):
            win = rasterio.windows.Window(0, r0, W, min(BLOCK, H - r0))
            arr = ds.read(window=win)
            ok = arr[6] < QUALITY_NODATA
            usable[r0:r0 + arr.shape[1]] = ok
            if rule is not None:
                bare[r0:r0 + arr.shape[1]] = bare_soil_like(arr[:5], rule) & ok
    return usable, bare


def sample_tile(tile: str, year: int, bcfg: BuiltupConfig, cfg: Config) -> Ref:
    """Write the per-tile stage-2 sample part. Idempotent."""
    key = sample_key(bcfg, cfg)
    out = builtup_sample_part_path(tile, year, key)
    if out.exists():
        log.info("%s: built-up sample part exists, skipping", tile)
        return out
    refs = {m: composite_path(tile, year, m) for m in MONTHS}
    missing = [p.name for p in refs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{tile}: missing composites {missing}; run `composite` first")
    need = {"builtup labels (run `builtup-labels`)": [builtup_label_path(tile, year), builtup_fraction_path(tile, year)],
            "stage-1 label codes (run `labels`)": [label_codes_path(tile, year)]}
    for what, ps in need.items():
        for p in ps:
            if not p.exists():
                raise FileNotFoundError(f"{tile}: {p.name} missing; {what}")
    with read_all(list(refs.values())) as local:
        return _write_part(tile, year, bcfg, cfg, out, dict(zip(refs, local)))


def _write_part(tile: str, year: int, bcfg: BuiltupConfig, cfg: Config, out: Ref, paths: dict[int, Path]) -> Ref:
    with builtup_label_path(tile, year).read() as lp, rasterio.open(lp) as ds:
        label3 = ds.read(1)
        stored = ds.tags().get("inputs_hash")
    if stored != bcfg.label_fingerprint():
        raise ValueError(f"{tile}: built-up labels were built with different settings; re-run `builtup-labels`")
    with builtup_fraction_path(tile, year).read() as fp, rasterio.open(fp) as ds:
        fraction = ds.read(1)
    with label_codes_path(tile, year).read() as cp, rasterio.open(cp) as ds:
        codes_all = ds.read()
    eligible = eligible_mask(codes_all, cfg)
    if not (eligible & (label3 != UNLABELLED)).any():
        raise ValueError(f"{tile}: no labelled pixels are built-up in both WorldCover and Esri 2021")
    log.info("%s: %.2f%% of pixels eligible (WorldCover and Esri both human_made)", tile,
             100 * eligible.mean())

    rule = bcfg.bare_soil if bcfg.bare_soil.enabled else None
    n_month = max(1, bcfg.sampling.per_class_per_tile // len(MONTHS))
    w = label3.shape[1]
    groups = list(bcfg.features.groups)
    parts, names = [], None
    for m in MONTHS:
        usable, bare = _month_masks(paths[m], rule)
        label = stage2_label(label3, eligible, bare)
        if bare is not None:
            n_b = int(((label3 == BUILDING) & eligible).sum())
            dropped = n_b - int((label == BUILDING).sum())
            log.info("%s month %02d: bare-soil filter dropped %d of %d building pixels", tile, m, dropped, n_b)
        idx = draw_samples(label, usable, [OTHER, BUILDING], n_month, bcfg.sampling.seed, f"{tile}:{m}")
        rows, cols = idx // w, idx % w
        names, feats = patch_features(paths[m], rows, cols, m, groups)
        parts.append({"month": np.full(len(idx), m, np.uint8), "row": rows.astype(np.int32),
                      "col": cols.astype(np.int32), "worldcover_code": codes_all[0][rows, cols],
                      "esri_code": codes_all[1][rows, cols], "label": label[rows, cols],
                      "building_fraction": fraction[rows, cols], "feats": feats})
        log.info("%s month %02d: %d samples (%d building)", tile, m, len(idx), int((label[rows, cols] == BUILDING).sum()))

    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    n = len(cat("row"))
    feats = np.concatenate([p["feats"] for p in parts])
    if "single_temporal" in groups:   # month-independent: compute once per distinct pixel, then look up
        lin = cat("row").astype(np.int64) * w + cat("col")
        uniq, inv = np.unique(lin, return_inverse=True)
        tnames, tf = temporal_at_pixels(paths, (uniq // w).astype(np.int64), (uniq % w).astype(np.int64))
        feats, names = np.concatenate([feats, tf[inv]], axis=1), [*names, *tnames]
        log.info("%s: temporal features for %d distinct pixels", tile, len(uniq))
    table = {"tile": pa.array([tile] * n, pa.string()), "month": pa.array(cat("month"), pa.uint8()),
             "row": pa.array(cat("row"), pa.int32()), "col": pa.array(cat("col"), pa.int32()),
             "worldcover_code": pa.array(cat("worldcover_code"), pa.uint8()),
             "esri_code": pa.array(cat("esri_code"), pa.uint8()),
             "hand_label_id": pa.array(np.zeros(n, np.int32)),  # column kept for stage-1 table compatibility
             "label": pa.array(cat("label"), pa.uint8()),
             "building_fraction": pa.array(cat("building_fraction"), pa.float32())}
    for i, nm in enumerate(names):
        table[nm] = pa.array(feats[:, i], pa.float32(), from_pandas=False)
    with out.write() as tmp:
        pq.write_table(pa.table(table), tmp, compression="zstd")
    log.info("%s: wrote %d samples", tile, n)
    return out


def build_sample_table(tiles: list[str], year: int, bcfg: BuiltupConfig, cfg: Config) -> Ref:
    """Sample every tile, then merge the parts into one table (rebuilt each run)."""
    parts = [sample_tile(t, year, bcfg, cfg) for t in tiles]
    out = builtup_sample_table_path(year, sample_key(bcfg, cfg))
    with read_all(parts) as local:
        table = pa.concat_tables([pq.read_table(p) for p in local])
    with out.write() as tmp:
        pq.write_table(table, tmp, compression="zstd")
    log.info("built-up sample table: %s (%d rows, %d tiles)", out, table.num_rows, len(tiles))
    return out
