"""Full-tile holdout evaluation: predict every month of each holdout tile and score it against the month's labels.

The labels are the static OSM labels with the monthly water overlay (``water.monthly_labels``). Only pixels with a
class label (water, agricultural, building, other_human_made, other) and a prediction are scored: unlabelled pixels,
partial-building boundary pixels (254) and pixels whose anchor composite is missing (255 in the prediction) are not.
A partial-building pixel is scored by argmax only in the sense that the prediction is the argmax; it has no label, so it is not scored.

Per tile, per month and pooled over the holdout tiles: a confusion matrix (rows true, columns predicted) and per-class
precision / recall / F1. A class with fewer than ``min_class_pixels`` pixels in the tile is ``insufficient``: it is
reported as such (no F1) and left out of the macro-F1. A class with no true and no predicted pixel is ``absent``.
A run with a holdout month missing does not pass. Gates (``config.evaluation``) are checked per holdout tile: macro-F1, building F1, agricultural precision.
A gate whose class is insufficient or absent is ``insufficient``: neither pass nor fail, and the run does not pass.
"""
from __future__ import annotations

import logging

import numpy as np
import rasterio

from .config import Config, Evaluation
from .paths import composite_path, composite_water_path, evaluation_path, prediction_path
from .predict import predict_tile_month
from .report import CLASS_NAMES, insufficient_classes, tile_class_counts
from .runs import read_manifest, resolve_run
from .storage import Ref
from .water import monthly_labels

log = logging.getLogger("landcover_v3.evaluate")
N = len(CLASS_NAMES)
NAMES = [CLASS_NAMES[i] for i in range(N)]


def confusion(label: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """``N x N`` counts (rows true, columns predicted) over the pixels that have both a class label and a prediction."""
    ok = (label < N) & (pred < N)
    return np.bincount(label[ok].astype(np.int64) * N + pred[ok], minlength=N * N).reshape(N, N)


def class_metrics(conf: np.ndarray, insufficient: list[str]) -> dict[str, dict]:
    out = {}
    for i, name in enumerate(NAMES):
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


def macro_f1(classes: dict[str, dict]) -> float | None:
    f1s = [c["f1"] for c in classes.values() if c["status"] == "ok"]
    return float(np.mean(f1s)) if f1s else None


def gates(metrics: dict, rule: Evaluation) -> dict[str, dict]:
    """pass / fail / insufficient per gate; ``metrics`` has ``macro_f1`` and ``classes``."""
    cls = metrics["classes"]
    agri = cls["agricultural"]
    # true agricultural pixels but none predicted: precision is undefined, yet that is a failure, not missing data
    agri_p = (agri["precision"] if agri["precision"] is not None else 0.0) if agri["status"] == "ok" and agri["support"] else None
    specs = {"macro_f1": (metrics["macro_f1"], rule.macro_f1),
             "building_f1": (cls["building"].get("f1") if cls["building"]["status"] == "ok" else None, rule.building_f1),
             "agri_precision": (agri_p, rule.agri_precision)}
    return {k: {"value": v, "threshold": t, "status": "insufficient" if v is None else "pass" if v >= t else "fail"}
            for k, (v, t) in specs.items()}


def _summary(conf: np.ndarray, insufficient: list[str]) -> dict:
    classes = class_metrics(conf, insufficient)
    return {"scored_px": int(conf.sum()), "classes": classes, "macro_f1": macro_f1(classes),
            "confusion": {"classes": NAMES, "matrix": conf.tolist()}}


def _score_month(cfg: Config, run: Ref, mode: str, tile: str, year: int, month: int) -> np.ndarray:
    pred_ref = prediction_path(run.name, tile, year, month)
    if not pred_ref.exists():
        predict_tile_month(run, tile, year, month, mode)
    with pred_ref.read() as p, rasterio.open(p) as ds:
        pred = ds.read(1)
    return confusion(monthly_labels(cfg, tile, year, month), pred)


def evaluate_run(cfg: Config, run: Ref | str, tiles: list[str] | None = None, mode: str = "single") -> dict:
    run = resolve_run(run)
    tiles = tiles or cfg.tiles.holdout
    bad = [t for t in tiles if t not in cfg.tiles.holdout]
    if bad:
        raise ValueError(f"only holdout tiles are evaluated, not {bad}")
    manifest = read_manifest(run)
    report_tiles, pooled, pooled_insuff = {}, np.zeros((N, N), np.int64), None
    for tile in tiles:
        have = [(y, m) for y, m in cfg.window.months()
                if composite_path(tile, y, m).exists() and composite_water_path(tile, y, m).exists()]
        if not have:
            raise FileNotFoundError(f"{tile}: no composites with water sidecars; run `composites build`")
        insuff = insufficient_classes(tile_class_counts(cfg, tile), cfg.labels.min_class_pixels)
        months, total = {}, np.zeros((N, N), np.int64)
        for y, m in have:
            c = _score_month(cfg, run, mode, tile, y, m)
            months[f"{y}-{m:02d}"] = _summary(c, insuff)
            total += c
            log.info("%s %d-%02d scored %d px", tile, y, m, c.sum())
        t = _summary(total, insuff)
        t.update(months=months, insufficient=insuff, gates=gates(t, cfg.evaluation),
                 missing_months=[f"{y}-{m:02d}" for y, m in cfg.window.months() if (y, m) not in have])
        report_tiles[tile] = t
        pooled += total
        pooled_insuff = insuff if pooled_insuff is None else [c for c in pooled_insuff if c in insuff]
    overall = _summary(pooled, pooled_insuff or [])
    statuses = [g["status"] for t in report_tiles.values() for g in t["gates"].values()]
    rep = {"run": run.name, "mode": mode, "label_fingerprint": manifest.get("labels", {}).get("fingerprint"),
           "thresholds": cfg.evaluation.model_dump(), "tiles": report_tiles, "overall": overall,
           "passed": all(s == "pass" for s in statuses) and not any(t["missing_months"] for t in report_tiles.values())}
    evaluation_path(run.name, ".json").write_json(rep, indent=2)
    evaluation_path(run.name, ".md").write_text(render_markdown(rep))
    return rep


def _f(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def render_markdown(rep: dict) -> str:
    lines = [f"# Holdout evaluation: run {rep['run']} ({rep['mode']})", "",
             f"**{'PASS' if rep['passed'] else 'NOT PASSED'}** (gates must pass on every holdout tile; "
             f"an insufficient class leaves its gate `insufficient`)", ""]
    for tile, t in rep["tiles"].items():
        lines += [f"## {tile}", "", "| gate | value | threshold | status |", "|---|---|---|---|"]
        lines += [f"| {k} | {_f(g['value'])} | {g['threshold']} | {g['status']} |" for k, g in t["gates"].items()]
        if t["missing_months"]:
            lines += ["", f"Missing months (not scored): {', '.join(t['missing_months'])}"]
        lines += ["", f"Scored pixels {t['scored_px']}, macro-F1 {_f(t['macro_f1'])}", "",
                  "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for name, c in t["classes"].items():
            lines.append(f"| {name} | insufficient | | | |" if c["status"] == "insufficient" else
                         f"| {name} | {_f(c['precision'])} | {_f(c['recall'])} | {_f(c['f1'])} | {c['support']} |")
        lines += ["", "Confusion (rows true, columns predicted: " + ", ".join(NAMES) + ")", "", "```"]
        lines += [" ".join(f"{v:>9}" for v in row) for row in t["confusion"]["matrix"]]
        lines += ["```", "", "| month | scored px | macro-F1 |", "|---|---|---|"]
        lines += [f"| {m} | {s['scored_px']} | {_f(s['macro_f1'])} |" for m, s in t["months"].items()]
        lines.append("")
    o = rep["overall"]
    lines += ["## All holdout tiles", "", f"Scored pixels {o['scored_px']}, macro-F1 {_f(o['macro_f1'])}", ""]
    return "\n".join(lines)
