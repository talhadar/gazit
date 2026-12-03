"""Label coverage report: per tile and class, how many pixels are labelled, how many are left out of training and why.

Counts come from the written label rasters (band ``label``, the training band) of every built month of the tile, so the
report shows what training would see. The reasons a pixel is left out are recomputed from the same inputs the labels used
(fractions, the month's SCL sidecar, the WorldCover / Esri check raster) and are mutually exclusive:

``no_valid_scl``        the month's SCL water share has no valid observation
``water_disagreement``  OSM and SCL disagree about water, or the SCL share lies between the two thresholds
``mixed``               some OSM building / infrastructure / farmland cover, but no class reaches its threshold
``worldcover_check`` / ``esri_check`` / ``both_checks``
                        no OSM cover and dry, but WorldCover / Esri / both say cropland or built-up (removed from ``other``)

Class counts are per month (mean over the built months); a class whose mean is below ``labels.min_class_pixels`` is
flagged skipped on that tile.
"""
from __future__ import annotations

import logging

import numpy as np
import rasterio

from .config import Config
from .labels import water_masks
from .paths import (agricultural_fraction_path, building_fraction_path, label_path, osm_water_fraction_path, other_check_path,
                    other_human_made_fraction_path, report_json_path, report_md_path, report_preview_path, water_share_path)

log = logging.getLogger("landcover_v3.report")

REASONS = ("no_valid_scl", "water_disagreement", "mixed", "worldcover_check", "esri_check", "both_checks")


def left_out_masks(b, o, a, osm_water, scl, wc, es, train, cfg: Config) -> dict[str, np.ndarray]:
    """Exclusive bool masks, one per reason, of the pixels that ``train`` leaves at nodata."""
    out = train == cfg.classes.nodata
    is_water, is_dry = water_masks(osm_water, scl, cfg)
    known = np.isfinite(scl)
    undecided = out & known & ~(is_water | is_dry)
    decided = out & known & (is_water | is_dry)
    covered = (b > 0) | (o > 0) | (a > 0)
    bare = decided & ~covered
    wc, es = wc.astype(bool), es.astype(bool)
    return {"no_valid_scl": out & ~known, "water_disagreement": undecided, "mixed": decided & covered,
            "worldcover_check": bare & wc & ~es, "esri_check": bare & es & ~wc, "both_checks": bare & wc & es}


def _read(ref) -> np.ndarray:
    with ref.read() as p, rasterio.open(p) as ds:
        return ds.read()


def month_counts(train, masks, cfg: Config) -> dict:
    return {"classes": {k: int((train == v).sum()) for k, v in cfg.classes.codes.items()},
            "left_out": {r: int(masks[r].sum()) for r in REASONS}, "not_trained": int((train == cfg.classes.nodata).sum())}


def summarise_tile(tile: str, role: str, per_month: dict[int, dict], n_pixels: int, missing: list[int], cfg: Config) -> dict:
    """Aggregate monthly counts into per-class and per-reason means; flag classes below ``min_class_pixels``."""
    k = len(per_month)

    def stat(values: list[int]) -> dict:
        mean = sum(values) / k if k else 0.0
        return {"pixels_per_month": round(mean, 1), "share": mean / n_pixels if n_pixels else 0.0,
                "min": min(values, default=0), "max": max(values, default=0)}

    classes = {}
    for name in cfg.classes.codes:
        s = stat([c["classes"][name] for c in per_month.values()])
        s["skipped"] = s["pixels_per_month"] < cfg.labels.min_class_pixels
        classes[name] = s
    left_out = {r: stat([c["left_out"][r] for c in per_month.values()]) for r in REASONS}
    return {"tile": tile, "role": role, "pixels": n_pixels, "months_built": sorted(per_month), "months_missing": missing,
            "classes": classes, "not_trained": stat([c["not_trained"] for c in per_month.values()]), "left_out": left_out,
            "months": {f"{m:02d}": c for m, c in sorted(per_month.items())}}


def tile_report(tile: str, role: str, cfg: Config, months: list[int] | None = None) -> dict:
    year = cfg.year
    fr = [_read(p(tile, year))[0] for p in (building_fraction_path, other_human_made_fraction_path, agricultural_fraction_path,
                                            osm_water_fraction_path)]
    chk = _read(other_check_path(tile, year))
    per_month, missing = {}, []
    n_pixels = fr[0].size
    for m in months or range(1, 13):
        if not label_path(tile, year, m).exists() or not water_share_path(tile, year, m).exists():
            missing.append(m)
            continue
        train = _read(label_path(tile, year, m))[0]
        scl = _read(water_share_path(tile, year, m))[0]
        per_month[m] = month_counts(train, left_out_masks(*fr, scl, chk[0], chk[1], train, cfg), cfg)
    if missing:
        log.warning("%s: no labels for months %s (run `labels` first); they are not in the report", tile, missing)
    return summarise_tile(tile, role, per_month, n_pixels, missing, cfg)


def pick_windows(train: np.ndarray, cfg: Config, n: int, size: int) -> list[tuple[int, int, int, int]]:
    """Up to ``n`` non-overlapping (col, row, w, h) windows on a ``size`` grid, the most class-diverse first
    (entropy of the labelled class shares; windows less than half labelled are ignored)."""
    codes = list(cfg.classes.codes.values())
    H, W = train.shape
    scored = []
    for r in range(0, H - size + 1, size):
        for c in range(0, W - size + 1, size):
            win = train[r:r + size, c:c + size]
            labelled = win[win != cfg.classes.nodata]
            if labelled.size < 0.5 * win.size:
                continue
            p = np.array([(labelled == k).sum() for k in codes], float) / labelled.size
            p = p[p > 0]
            scored.append((float(-(p * np.log(p)).sum()), c, r))
    scored.sort(key=lambda t: (-t[0], t[2], t[1]))
    return [(c, r, size, size) for _, c, r in scored[:n]]


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    names = list(cfg["classes"])
    L = ["# v3 label coverage report", "",
         f"- OSM snapshot: **{cfg['osm_snapshot']}**   year: {cfg['year']}   label fingerprint: `{cfg['label_fingerprint']}`",
         f"- Thresholds: building >= {cfg['labels']['building_min_fraction']}, other_human_made >= {cfg['labels']['other_human_made_min_fraction']}, "
         f"agricultural >= {cfg['labels']['agricultural_min_fraction']}, OSM water >= {cfg['labels']['water_min_fraction']} with SCL >= "
         f"{cfg['labels']['scl_water_min']} (not-water: SCL <= {cfg['labels']['scl_not_water_max']}); "
         f"min_class_pixels {cfg['labels']['min_class_pixels']} (monthly mean per tile)",
         f"- `other` check (removes pixels from other): WorldCover codes {cfg['labels']['other_check']['worldcover']}, "
         f"Esri codes {cfg['labels']['other_check']['esri']}", "", "## Tags", ""]
    for k, v in cfg["tags"].items():
        L.append(f"- **{k}**: `{v}`")
    L += ["", "## Labelled pixels per month (mean), share of the tile in brackets; *skipped* = below `min_class_pixels`", "",
          "| tile | role | months | " + " | ".join(names) + " | not trained |", "|---|---|---|" + "---|" * (len(names) + 1)]
    for t in report["tiles"]:
        cells = [f"{t['classes'][n]['pixels_per_month']:,.0f} ({100 * t['classes'][n]['share']:.2f}%)"
                 + (" *skipped*" if t["classes"][n]["skipped"] else "") for n in names]
        L.append(f"| {t['tile']} | {t['role']} | {len(t['months_built'])}/12 | " + " | ".join(cells)
                 + f" | {100 * t['not_trained']['share']:.2f}% |")
    L += ["", "## Left out of training, share of tile pixels (mean over months)", "",
          "| tile | " + " | ".join(REASONS) + " |", "|---|" + "---|" * len(REASONS)]
    for t in report["tiles"]:
        L.append(f"| {t['tile']} | " + " | ".join(f"{100 * t['left_out'][r]['share']:.2f}%" for r in REASONS) + " |")
    skipped = [f"{t['tile']}: {', '.join(n for n in names if t['classes'][n]['skipped'])}" for t in report["tiles"]
               if any(t["classes"][n]["skipped"] for n in names)]
    L += ["", "## Skipped classes", ""] + ([f"- {s}" for s in skipped] or ["- none"])
    if report.get("previews"):
        L += ["", "## Previews", ""] + [f"- `{p}`" for p in report["previews"]]
    return "\n".join(L) + "\n"


def config_summary(cfg: Config) -> dict:
    o = cfg.osm
    return {"year": cfg.year, "osm_snapshot": o.snapshot, "label_fingerprint": cfg.label_fingerprint(),
            "classes": cfg.classes.codes, "labels": cfg.labels.model_dump(mode="json"),
            "tags": {"building": o.building.ohsome_filter(), "roads": o.other_human_made.roads_filter(),
                     "rail": o.other_human_made.rail_filter(), "other_human_made areas": o.other_human_made.areas_filter(),
                     "water": o.water.ohsome_filter(), "agricultural": o.agricultural.ohsome_filter(),
                     "other": "no building / infrastructure / farmland cover, dry, and not flagged by WorldCover / Esri"}}


def make_previews(tile: str, cfg: Config) -> list[str]:
    """Preview PNGs of the most class-diverse windows of the tile in ``report.preview_month``; returns their locations."""
    from .preview import preview_png
    r, year, m = cfg.report, cfg.year, cfg.report.preview_month
    if not r.previews_per_tile:
        return []
    if not label_path(tile, year, m).exists():
        log.warning("%s: no label raster for preview month %d, no previews", tile, m)
        return []
    wins = pick_windows(_read(label_path(tile, year, m))[0], cfg, r.previews_per_tile, r.preview_size)
    out = []
    for col, row, w, h in wins:
        ref = report_preview_path(tile, year, m, col, row, w)
        with ref.write() as tmp:
            preview_png(tile, cfg, m, tmp, (col, row, w, h))
        out.append(str(ref))
    return out


def build_report(tiles: list[str], cfg: Config, months: list[int] | None = None, previews: bool = True) -> dict:
    """Write ``coverage.json`` and ``coverage.md`` (plus previews) for ``tiles`` and return the report."""
    roles = {**{t: "train" for t in cfg.tiles.train}, **{t: "holdout" for t in cfg.tiles.holdout}}
    rep = {"config": config_summary(cfg), "tiles": [], "previews": []}
    for t in tiles:
        rep["tiles"].append(tile_report(t, roles.get(t, "other"), cfg, months))
        if previews:
            rep["previews"] += make_previews(t, cfg)
    report_json_path().write_json(rep)
    report_md_path().write_text(render_markdown(rep))
    return rep
