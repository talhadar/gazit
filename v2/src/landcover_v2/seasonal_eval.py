"""Seasonal-model evaluation: CV broken down by anchor month, the acceptance comparison against a baseline run,
and holdout-tile scoring with all 12 months of the label year as anchors."""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from landcover.config import Config
from landcover.paths import composite_path, label_path
from landcover.runs import read_manifest, resolve_run, run_id
from landcover.storage import Ref, read_all
from landcover.train import class_metrics

from . import seasonal

log = logging.getLogger("landcover_v2.seasonal_eval")

# Acceptance thresholds on the mean CV metrics (seasonal minus baseline), see the PRD.
AGRI_PRECISION_MIN_GAIN = 0.05
AGRI_RECALL_MIN_DELTA = -0.02
MACRO_F1_MIN_DELTA = 0.0


def month_metrics(y: np.ndarray, pred: np.ndarray, months: np.ndarray, n_classes: int) -> dict[str, dict]:
    """``class_metrics`` per anchor calendar month (keys "1".."12", only months present)."""
    return {str(int(m)): {**class_metrics(y[months == m], pred[months == m], n_classes), "n": int((months == m).sum())}
            for m in sorted(np.unique(months))}


def _mean_class_metric(cv: dict, key: str, cls: int) -> float:
    vals = [m[key][cls] for m in cv["folds"].values() if m[key][cls] is not None]
    return float(np.mean(vals)) if vals else float("nan")


def acceptance(before: dict, after: dict, agri: int) -> dict:
    """Mean agricultural precision/recall and macro-F1 over the CV folds, before vs after, with pass/fail against
    +0.05 precision, -0.02 recall and >=0 macro-F1. ``before``/``after`` are ``cv_metrics.json`` contents."""
    def entry(b, a, threshold):
        d = a - b   # compared unrounded; NaN (no usable folds) fails
        return {"before": None if np.isnan(b) else round(b, 4), "after": None if np.isnan(a) else round(a, 4),
                "delta": None if np.isnan(d) else round(d, 4), "threshold": threshold,
                "pass": bool(d >= threshold - 1e-9)}
    out = {"agri_precision": entry(_mean_class_metric(before, "precision", agri), _mean_class_metric(after, "precision", agri),
                                   AGRI_PRECISION_MIN_GAIN),
           "agri_recall": entry(_mean_class_metric(before, "recall", agri), _mean_class_metric(after, "recall", agri),
                                AGRI_RECALL_MIN_DELTA),
           "macro_f1": entry(before["mean_macro_f1"], after["mean_macro_f1"], MACRO_F1_MIN_DELTA)}
    out["pass"] = all(v["pass"] for v in out.values())
    return out


def agri_class(cfg: Config) -> int:
    for k, v in cfg.classes.names.items():
        if v == "agricultural":
            return k
    raise ValueError("config has no `agricultural` class")


def score_holdout(tiles: list[str], year: int, cfg: Config, run: "Ref | str | Path", workers: int | None = 1,
                  months: "list[int] | None" = None) -> dict:
    """Predict every holdout tile with each of the 12 months of ``year`` as anchor (lags wrap within the year) and
    score it against the tile's label map. ``months`` limits the anchors scored (default all 12; lags still
    come from the full year). Evaluation only; nothing here touches training."""
    from .seasonal_predict import predict_seasonal
    run = resolve_run(run)
    manifest = read_manifest(run)
    offsets = list(manifest["lag_offsets"])
    in_train = set(tiles) & (set(cfg.tiles.train) | set(manifest["train_tiles"]))
    if in_train or not tiles:
        raise ValueError(f"holdout scoring needs holdout tiles that were never trained on; got {sorted(in_train) or 'none'}")
    n, nodata, agri = len(cfg.classes.names), cfg.classes.nodata, agri_class(cfg)
    result: dict = {"run": run_id(run), "year": year, "lag_offsets": offsets, "tiles": {}}
    for tile in tiles:
        with label_path(tile, year).read() as lp, rasterio.open(lp) as ds:
            label = ds.read(1)
        refs = {m: composite_path(tile, year, m) for m in range(1, 13)}
        missing = [p.name for p in refs.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{tile}: missing composites {missing}")
        per_month: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            for m, ref in refs.items():
                if months and m not in months:
                    continue
                lag_refs = [refs[seasonal.lag_month(m, k)] for k in offsets]
                with read_all([ref, *lag_refs]) as (anchor, *lags):
                    out = predict_seasonal(anchor, lags, cfg, run, manifest, month=m, out_dir=Path(tmp),
                                           workers=workers, classes_only=True, force=True, wrap=True)
                with rasterio.open(Path(tmp) / out.name) as ds:
                    pred = ds.read(1)
                v = (label != nodata) & (pred != nodata)
                per_month[str(m)] = {**class_metrics(label[v].astype(int), pred[v].astype(int), n), "n": int(v.sum())}
                log.info("%s anchor %02d: macroF1=%.3f", tile, m, per_month[str(m)]["macro_f1"])
        result["tiles"][tile] = {"months": per_month, **_summary(per_month, agri)}
    result["summary"] = _summary({f"{t}:{m}": v for t, d in result["tiles"].items() for m, v in d["months"].items()}, agri)
    return result


def _summary(per_month: dict, agri: int) -> dict:
    def mean(f):
        vals = [f(m) for m in per_month.values() if f(m) is not None]
        return round(float(np.mean(vals)), 4) if vals else None
    return {"mean_macro_f1": mean(lambda m: m["macro_f1"]), "mean_agri_precision": mean(lambda m: m["precision"][agri]),
            "mean_agri_recall": mean(lambda m: m["recall"][agri])}


def write_holdout_report(result: dict, run: "Ref | str | Path", agri: int) -> Ref:
    """Write ``evaluation/holdout_seasonal.json`` and a per-tile, per-month markdown table into the run."""
    run = resolve_run(run)
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = [f"# Holdout scoring: {result['run']}", "", "| tile | anchor | macro-F1 | agri precision | agri recall | pixels |",
             "|---|---|---|---|---|---|"]
    for tile, d in result["tiles"].items():
        for m, v in d["months"].items():
            lines.append(f"| {tile} | {int(m):02d} | {f(v['macro_f1'])} | {f(v['precision'][agri])} | "
                         f"{f(v['recall'][agri])} | {v['n']} |")
        lines.append(f"| **{tile}** | mean | {f(d['mean_macro_f1'])} | {f(d['mean_agri_precision'])} | "
                     f"{f(d['mean_agri_recall'])} | |")
    s = result["summary"]
    lines.append(f"| **all** | mean | {f(s['mean_macro_f1'])} | {f(s['mean_agri_precision'])} | {f(s['mean_agri_recall'])} | |")
    out = run / "evaluation"
    (out / "holdout_seasonal.json").write_text(json.dumps(result, indent=2))
    (out / "holdout_seasonal.md").write_text("\n".join(lines) + "\n")
    return out / "holdout_seasonal.md"
