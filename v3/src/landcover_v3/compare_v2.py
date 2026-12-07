"""Score existing v2 class maps against the v3 labels, side by side with a v3 run, on four collapsed classes.

v2 maps are plain GeoTIFF files read from a folder (no v2 code is imported). A map is found by name:
``<tile>_<YYYYMM>*class*.tif`` anywhere under the folder. v2 codes: 0 water, 1 agricultural, 2 human_made,
3 other, 4 building, 5 other_human_made, 255 nodata. The refined v2 codes 2, 4 and 5 are all "built-up", so they
collapse to ``human_made``; the v3 classes building + other_human_made collapse the same way, in labels and in the run's
predictions. Only pixels with a class label that both v2 and v3 classified are scored, for both, so the two columns are
comparable. A holdout tile-month without a v2 map is reported as missing and scored for neither. Classes below
``labels.min_class_pixels`` in the tile (collapsed counts) are ``insufficient``, as in ``evaluate``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio

from .config import Config
from .evaluate import _f
from .paths import composite_path, composite_water_path, evaluation_path, prediction_path
from .predict import predict_tile_month
from .report import insufficient_classes, tile_class_counts
from .runs import resolve_run
from .storage import Ref
from .water import monthly_labels

log = logging.getLogger("landcover_v3.compare_v2")
CLASSES = ["water", "agricultural", "human_made", "other"]
K = len(CLASSES)
# v3 code (water, agricultural, building, other_human_made, other) -> collapsed index
V3_TO_COLLAPSED = np.array([0, 1, 2, 2, 3], np.uint8)
# v2 code (0 water, 1 agri, 2 human_made, 3 other, 4 building, 5 other_human_made) -> collapsed index
V2_TO_COLLAPSED = np.array([0, 1, 2, 3, 2, 2], np.uint8)
NODATA = 255


def _collapse(arr: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Codes -> collapsed index; anything outside the table (unlabelled, partial, nodata) becomes 255."""
    out = np.full(arr.shape, NODATA, np.uint8)
    ok = arr < len(table)
    out[ok] = table[arr[ok]]
    return out


def collapse_v3(arr: np.ndarray) -> np.ndarray:
    return _collapse(arr, V3_TO_COLLAPSED)


def collapse_v2(arr: np.ndarray) -> np.ndarray:
    return _collapse(arr, V2_TO_COLLAPSED)


def confusion(label: np.ndarray, pred: np.ndarray, ok: np.ndarray) -> np.ndarray:
    return np.bincount(label[ok].astype(np.int64) * K + pred[ok], minlength=K * K).reshape(K, K)


def class_metrics(conf: np.ndarray, insufficient: list[str]) -> dict[str, dict]:
    out = {}
    for i, name in enumerate(CLASSES):
        if name in insufficient:
            out[name] = {"status": "insufficient"}
            continue
        tp, true, pred = int(conf[i, i]), int(conf[i].sum()), int(conf[:, i].sum())
        if true == 0 and pred == 0:
            out[name] = {"precision": None, "recall": None, "f1": None, "support": 0, "status": "absent"}
            continue
        out[name] = {"precision": tp / pred if pred else None, "recall": tp / true if true else None,
                     "f1": 2 * tp / (true + pred), "support": true, "status": "ok"}
    return out


def _summary(conf: np.ndarray, insufficient: list[str]) -> dict:
    classes = class_metrics(conf, insufficient)
    f1s = [c["f1"] for c in classes.values() if c["status"] == "ok"]
    return {"scored_px": int(conf.sum()), "classes": classes, "macro_f1": float(np.mean(f1s)) if f1s else None,
            "confusion": {"classes": CLASSES, "matrix": conf.tolist()}}


def find_v2_map(folder: Path, tile: str, year: int, month: int) -> Path | None:
    found = sorted(folder.rglob(f"{tile}_{year}{month:02d}*class*.tif"))
    return found[0] if found else None


def _v3_prediction(run: Ref, mode: str, tile: str, year: int, month: int) -> np.ndarray:
    ref = prediction_path(run.name, tile, year, month)
    if not ref.exists():
        predict_tile_month(run, tile, year, month, mode)
    with ref.read() as p, rasterio.open(p) as ds:
        return ds.read(1)


def compare_v2(cfg: Config, run: Ref | str, v2_maps: Path, tiles: list[str] | None = None, mode: str = "single") -> dict:
    run = resolve_run(run)
    v2_maps = Path(v2_maps)
    if not v2_maps.is_dir():
        raise FileNotFoundError(f"v2 class-map folder not found: {v2_maps}")
    tiles = tiles or cfg.tiles.holdout
    bad = [t for t in tiles if t not in cfg.tiles.holdout]
    if bad:
        raise ValueError(f"only holdout tiles are compared, not {bad}")
    report_tiles, pooled = {}, {"v2": np.zeros((K, K), np.int64), "v3": np.zeros((K, K), np.int64)}
    pooled_insuff = None
    for tile in tiles:
        raw = tile_class_counts(cfg, tile)
        counts = {"water": raw.get("water", 0), "agricultural": raw.get("agricultural", 0),
                  "human_made": raw.get("building", 0) + raw.get("other_human_made", 0), "other": raw.get("other", 0)}
        insuff = insufficient_classes(counts, cfg.labels.min_class_pixels)
        insuff = [c for c in insuff if c in CLASSES]
        total = {"v2": np.zeros((K, K), np.int64), "v3": np.zeros((K, K), np.int64)}
        scored, missing = [], []
        for y, m in cfg.window.months():
            map_path = find_v2_map(v2_maps, tile, y, m)
            if map_path is None or not composite_path(tile, y, m).exists() or not composite_water_path(tile, y, m).exists():
                missing.append(f"{y}-{m:02d}")
                continue
            label = collapse_v3(monthly_labels(cfg, tile, y, m))
            with rasterio.open(map_path) as ds:
                v2 = collapse_v2(ds.read(1))
            if v2.shape != label.shape:
                raise ValueError(f"{map_path}: shape {v2.shape} does not match the {tile} label grid {label.shape}")
            v3 = collapse_v3(_v3_prediction(run, mode, tile, y, m))
            ok = (label < K) & (v2 < K) & (v3 < K)
            total["v2"] += confusion(label, v2, ok)
            total["v3"] += confusion(label, v3, ok)
            scored.append(f"{y}-{m:02d}")
            log.info("%s %d-%02d compared on %d px", tile, y, m, ok.sum())
        if not scored:
            raise FileNotFoundError(f"{tile}: no v2 class map under {v2_maps} matches a month of the window")
        report_tiles[tile] = {"v2": _summary(total["v2"], insuff), "v3": _summary(total["v3"], insuff),
                              "insufficient": insuff, "months": scored, "missing_months": missing}
        for k in pooled:
            pooled[k] += total[k]
        pooled_insuff = insuff if pooled_insuff is None else [c for c in pooled_insuff if c in insuff]
    rep = {"run": run.name, "mode": mode, "v2_maps": str(v2_maps), "classes": CLASSES,
           "tiles": report_tiles,
           "overall": {k: _summary(v, pooled_insuff or []) for k, v in pooled.items()}}
    evaluation_path(run.name, ".v2-comparison.json").write_json(rep, indent=2)
    evaluation_path(run.name, ".v2-comparison.md").write_text(render_markdown(rep))
    return rep


def _table(v2: dict, v3: dict) -> list[str]:
    lines = ["| class | v2 precision | v3 precision | v2 recall | v3 recall | v2 F1 | v3 F1 | support |",
             "|---|---|---|---|---|---|---|---|"]
    for name in CLASSES:
        a, b = v2["classes"][name], v3["classes"][name]
        if "insufficient" in (a["status"], b["status"]):
            lines.append(f"| {name} | insufficient | | | | | | |")
        else:
            lines.append(f"| {name} | {_f(a['precision'])} | {_f(b['precision'])} | {_f(a['recall'])} | {_f(b['recall'])} "
                         f"| {_f(a['f1'])} | {_f(b['f1'])} | {a['support']} |")
    lines.append(f"| macro-F1 | | | | | {_f(v2['macro_f1'])} | {_f(v3['macro_f1'])} | |")
    return lines


def render_markdown(rep: dict) -> str:
    lines = [f"# v2 vs v3 on collapsed classes: run {rep['run']} ({rep['mode']})", "",
             f"v2 maps from `{rep['v2_maps']}`. Classes: {', '.join(rep['classes'])} "
             "(building + other_human_made = human_made). Same pixels for both.", ""]
    for tile, t in rep["tiles"].items():
        lines += [f"## {tile}", "", f"Compared pixels {t['v2']['scored_px']}, months {', '.join(t['months'])}"]
        if t["missing_months"]:
            lines.append(f"Missing v2 maps (not scored): {', '.join(t['missing_months'])}")
        lines += [""] + _table(t["v2"], t["v3"]) + [""]
    o = rep["overall"]
    lines += ["## All holdout tiles", ""] + _table(o["v2"], o["v3"]) + [""]
    return "\n".join(lines)
