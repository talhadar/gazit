"""Label coverage report: per-tile class pixel counts, unlabelled share, OSM identity, thresholds and previews.

Class counts of a tile come from the static label raster (agricultural, building, other_human_made, other) and
water: the peak monthly water pixel count of the window's months that have an SCL sidecar, else the OSM water
pixels of the static raster. ``min_class_pixels`` decides per tile and class whether it is *sufficient*: a training
tile contributes no samples of an insufficient class; a holdout tile reports it as insufficient (not scored).
Previews show the most class-diverse windows of each tile: imagery | labels over imagery | coverage fractions |
SCL water share.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.windows import Window

from .config import Config
from .labels import (AGRICULTURAL, BUILDING, OTHER, OTHER_HUMAN_MADE, PARTIAL, UNLABELLED, WATER, label_fingerprint)
from .osm import pinned_extracts
from .paths import (composite_path, composite_water_path, label_meta_path, label_path, label_report_path,
                    label_report_preview_path)
from .water import monthly_labels

log = logging.getLogger("landcover_v3.report")

CLASS_NAMES = {WATER: "water", AGRICULTURAL: "agricultural", BUILDING: "building",
               OTHER_HUMAN_MADE: "other_human_made", OTHER: "other"}
COLOURS = {WATER: (0.1, 0.3, 0.9), AGRICULTURAL: (0.2, 0.8, 0.2), BUILDING: (1.0, 0.1, 0.1),
           OTHER_HUMAN_MADE: (1.0, 0.6, 0.1), OTHER: (0.6, 0.6, 0.2)}


def role_of(cfg: Config, tile: str) -> str:
    return "train" if tile in cfg.tiles.train else "holdout" if tile in cfg.tiles.holdout else "gaza"


def insufficient_classes(counts: dict[str, int], min_class_pixels: int) -> list[str]:
    """Classes whose pixel count in the tile is below ``min_class_pixels``."""
    return [c for c in CLASS_NAMES.values() if counts.get(c, 0) < min_class_pixels]


def sampleable_classes(counts: dict[str, int], min_class_pixels: int) -> list[str]:
    """Classes a training tile may contribute samples of."""
    bad = set(insufficient_classes(counts, min_class_pixels))
    return [c for c in CLASS_NAMES.values() if c not in bad]


def class_diversity(window_labels: np.ndarray, osm_water: np.ndarray) -> float:
    """Shannon entropy (bits) of the class mix of the labelled pixels, times the labelled share of the window.
    ``window_labels`` are static band-1 codes; ``osm_water`` marks OSM water pixels (counted as class water)."""
    lab = np.where(osm_water, WATER, window_labels)
    known = np.isin(lab, list(CLASS_NAMES))
    if not known.any():
        return 0.0
    p = np.bincount(lab[known], minlength=5)[:5] / known.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() * known.mean())


@dataclass
class _Scan:
    counts: dict[str, int]
    partial: int
    unlabelled: int
    total: int
    windows: list[tuple[float, int, int]]      # (diversity, row0, col0) of full-size windows


def _scan(cfg: Config, tile: str) -> _Scan:
    """One pass over the static raster in preview-window blocks: class counts and window diversity."""
    wp = cfg.report.window_px
    thr = cfg.labels.water.min_coverage * 100 - 1e-6
    counts = dict.fromkeys(CLASS_NAMES.values(), 0)
    partial = unlabelled = 0
    windows = []
    with label_path(tile).read() as lp, rasterio.open(lp) as ds:
        h, w = ds.shape
        for r in range(0, h, wp):
            for c in range(0, w, wp):
                win = Window(c, r, min(wp, w - c), min(wp, h - r))
                lab, osm_w = ds.read(1, window=win), ds.read(5, window=win) >= thr
                for code in (AGRICULTURAL, BUILDING, OTHER_HUMAN_MADE, OTHER):
                    counts[CLASS_NAMES[code]] += int((lab == code).sum())
                counts["water"] += int(osm_w.sum())
                partial += int((lab == PARTIAL).sum())
                unlabelled += int((lab == UNLABELLED).sum())
                if win.height == wp and win.width == wp:
                    windows.append((class_diversity(lab, osm_w), r, c))
    return _Scan(counts, partial, unlabelled, h * w, windows)


def tile_class_counts(cfg: Config, tile: str) -> dict[str, int]:
    """Pixels per class name of the tile's static labels (water = OSM water)."""
    return _scan(cfg, tile).counts


def _monthly_water(cfg: Config, tile: str) -> dict[str, dict]:
    """Per month with an SCL sidecar: pixel counts per class after the water overlay, and the unlabelled share."""
    out = {}
    for y, m in cfg.window.months():
        if not composite_water_path(tile, y, m).exists():
            continue
        lab = monthly_labels(cfg, tile, y, m)
        out[f"{y}-{m:02d}"] = {
            "counts": {n: int((lab == code).sum()) for code, n in CLASS_NAMES.items()},
            "unlabelled_share": round(float(((lab == UNLABELLED) | (lab == PARTIAL)).mean()), 4)}
    return out


def _stretch(rgb: np.ndarray) -> np.ndarray:
    valid = rgb.max(axis=0) > 0
    hi = np.percentile(rgb[:, valid], 98) if valid.any() else 1.0
    return np.clip(rgb / max(float(hi), 1.0), 0, 1)


def _imagery_month(cfg: Config, tile: str) -> tuple[int, int] | None:
    return next(((y, m) for y, m in cfg.window.months() if composite_path(tile, y, m).exists()), None)


def write_previews(cfg: Config, tile: str, windows: list[tuple[float, int, int]]) -> list[str]:
    """PNGs of the most class-diverse windows; returns their storage keys (``str(Ref)``)."""
    ym = _imagery_month(cfg, tile)
    if ym is None or not windows:
        return []
    wp = cfg.report.window_px
    best = sorted(windows, key=lambda t: -t[0])[:cfg.report.preview_windows]
    written = []
    with composite_path(tile, *ym).read() as cp, rasterio.open(cp) as comp, \
            label_path(tile).read() as lp, rasterio.open(lp) as lab:
        names = list(comp.descriptions)
        idx = [names.index(b) + 1 for b in ("B04", "B03", "B02")] if "B04" in names else [3, 2, 1]
        share_ref = composite_water_path(tile, *ym)
        for n, (score, r, c) in enumerate(best, 1):
            win = Window(c, r, wp, wp)
            img = _stretch(comp.read(idx, window=win).astype(np.float32))
            static = lab.read(1, window=win)
            osm_w = lab.read(5, window=win) >= cfg.labels.water.min_coverage * 100 - 1e-6
            codes = np.where(osm_w, WATER, static)
            over = img.copy()
            for code, col in COLOURS.items():
                sel = codes == code
                over[:, sel] = 0.5 * img[:, sel] + 0.5 * np.array(col, np.float32)[:, None]
            # fractions: building red, other_human_made orange, agricultural green, other olive, water blue (strongest wins)
            frac = np.zeros_like(img)
            for band, code in ((6, OTHER), (4, AGRICULTURAL), (3, OTHER_HUMAN_MADE), (5, WATER), (2, BUILDING)):
                f = lab.read(band, window=win).astype(np.float32)[None] / 100
                frac = frac * (1 - f) + np.array(COLOURS[code], np.float32)[:, None, None] * f
            if share_ref.exists():
                with share_ref.read() as sp, rasterio.open(sp) as ss:
                    share = np.nan_to_num(ss.read(1, window=win), nan=0.0).astype(np.float32)
                scl = np.stack([share * 0.1, share * 0.4 + (1 - share) * 0.1, share * 0.9 + (1 - share) * 0.1])
            else:
                scl = np.full_like(img, 0.5)       # no sidecar: neutral grey
            panel = np.concatenate([img, over, frac, scl], axis=2)
            ref = label_report_preview_path(tile, n)
            with ref.write() as staged, rasterio.open(staged, "w", driver="PNG", height=wp, width=panel.shape[2],
                                                      count=3, dtype="uint8") as dst:
                dst.write((np.clip(panel, 0, 1) * 255).astype(np.uint8))
            written.append(str(ref))
    return written


def tile_report(cfg: Config, tile: str, fingerprint: str) -> dict:
    role = role_of(cfg, tile)
    if not label_path(tile).exists() or not label_meta_path(tile).exists():
        return {"tile": tile, "role": role, "status": "missing", "problem": "no label raster: run `labels build`"}
    if label_meta_path(tile).read_json().get("fingerprint") != fingerprint:
        return {"tile": tile, "role": role, "status": "stale", "problem": "label raster is not up to date: run `labels build`"}
    scan = _scan(cfg, tile)
    monthly = _monthly_water(cfg, tile)
    counts = dict(scan.counts)
    if monthly:      # water varies by month: use its peak over the months that have an SCL sidecar
        counts["water"] = max(v["counts"]["water"] for v in monthly.values())
    lack = insufficient_classes(counts, cfg.labels.min_class_pixels)
    return {"tile": tile, "role": role, "status": "ok", "pixels": scan.total, "counts": counts,
            "partial_px": scan.partial, "unlabelled_px": scan.unlabelled,
            "unlabelled_share": round(scan.unlabelled / scan.total, 4),
            "partial_share": round(scan.partial / scan.total, 4),
            "insufficient": lack,
            "training_samples_from": sampleable_classes(counts, cfg.labels.min_class_pixels) if role == "train" else None,
            "water_months": monthly,
            "previews": write_previews(cfg, tile, scan.windows)}


def build_report(cfg: Config, tiles: list[str] | None = None) -> dict:
    extracts = pinned_extracts(cfg)
    fp = label_fingerprint(cfg, extracts)
    return {"fingerprint": fp, "config_hash": cfg.hash(),
            "osm": [{"region": e.region, "date": e.date, "sha256": e.sha256} for e in extracts],
            "thresholds": {"min_class_pixels": cfg.labels.min_class_pixels,
                           "building_min_coverage": cfg.labels.building.min_coverage,
                           "other_human_made_min_coverage": cfg.labels.other_human_made.min_coverage,
                           "agricultural_min_coverage": cfg.labels.agricultural.min_coverage,
                           "other_min_coverage": cfg.labels.other.min_coverage,
                           "other_clearance_m": cfg.labels.other.clearance_m,
                           "water_min_coverage": cfg.labels.water.min_coverage,
                           "water_min_valid_obs": cfg.labels.water.min_valid_obs},
            "tiles": [tile_report(cfg, t, fp) for t in tiles or cfg.tiles.all]}


def render_markdown(rep: dict) -> str:
    names = list(CLASS_NAMES.values())
    lines = ["# Label coverage report", "", f"- label fingerprint: `{rep['fingerprint']}`",
             f"- config hash: `{rep['config_hash']}`", "- OSM extracts: " +
             ", ".join(f"{e['region']} {e['date']} (sha256 `{e['sha256'][:12]}`)" for e in rep["osm"]),
             "- thresholds: " + ", ".join(f"{k}={v}" for k, v in rep["thresholds"].items()), "",
             "| tile | role | " + " | ".join(names) + " | partial | unlabelled | insufficient |",
             "|---|---|" + "---|" * (len(names) + 3)]
    for t in rep["tiles"]:
        if t["status"] != "ok":
            lines.append(f"| {t['tile']} | {t['role']} | {t['status'].upper()}: {t['problem']} |" + " |" * (len(names) + 2))
            continue
        lack = t["insufficient"]
        note = ("INSUFFICIENT: " if t["role"] == "holdout" and lack else "no samples: " if t["role"] == "train" and lack
                else "") + ", ".join(lack)
        lines.append(f"| {t['tile']} | {t['role']} | " + " | ".join(f"{t['counts'][n]:,}" for n in names) +
                     f" | {t['partial_share']:.1%} | {t['unlabelled_share']:.1%} | {note or '-'} |")
    previews = [(t["tile"], p) for t in rep["tiles"] if t["status"] == "ok" for p in t["previews"]]
    if previews:
        lines += ["", "## Previews (imagery | labels | fractions | SCL water share)", ""] + \
                 [f"- {tile}: `{p}`" for tile, p in previews]
    return "\n".join(lines) + "\n"


def write_report(cfg: Config, tiles: list[str] | None = None) -> dict:
    rep = build_report(cfg, tiles)
    label_report_path(".json").write_json(rep, indent=2)
    label_report_path(".md").write_text(render_markdown(rep))
    return rep
