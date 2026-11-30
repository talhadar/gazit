"""Evaluation on held-out tiles.

Two kinds of reference, reported separately:

* **WorldCover/Esri consensus** - natural (unbalanced) pixel populations, so plain pixel accuracy is
  already area-weighted. This measures agreement with the weak labels, not truth.
* **Independent hand-checked polygons** (``evaluation.test_set``) - class-balanced by construction, so
  overall accuracy is area-weighted with the mapped class areas (Olofsson et al. 2014 estimator).

The model map is also compared pixel-wise with WorldCover and Esri, and on the independent set all
three maps are scored against the same reference.
Everything is computed per tile and aggregated (confusion matrices summed).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import rasterio

from .config import Config, _same_location
from .labels import build_labels, combine, grid_from_raster, map_codes, rasterize_hand_labels, source_mapping
from .paths import label_codes_path, location, prediction_path
from .runs import resolve_run, run_id
from .storage import Ref

log = logging.getLogger("landcover.evaluate")


# ---------------------------------------------------------------- pure metrics

def confusion(ref: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    """cm[reference, predicted] over 1-D integer arrays (all values must be < n)."""
    return np.bincount(ref.astype(np.int64) * n + pred, minlength=n * n).reshape(n, n)


def _ratio(num: np.ndarray, den: np.ndarray) -> list:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return [None if not np.isfinite(v) else round(float(v), 4) for v in r]


def metrics_from_cm(cm: np.ndarray) -> dict:
    """Per-class precision/recall/F1, overall accuracy (pixel-weighted) and the confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec, rec = tp / cm.sum(0), tp / cm.sum(1)  # rows = reference
        f1 = 2 * prec * rec / (prec + rec)
    f1l = [None if not np.isfinite(v) else round(float(v), 4) for v in f1]
    return {"n": int(cm.sum()), "accuracy": round(float(tp.sum() / cm.sum()), 4) if cm.sum() else None,
            "precision": _ratio(tp, cm.sum(0)), "recall": _ratio(tp, cm.sum(1)), "f1": f1l,
            "macro_f1": round(float(np.nanmean(f1)), 4) if np.isfinite(f1).any() else None,
            "confusion_matrix": cm.tolist()}


def area_weighted_metrics(cm: np.ndarray, map_area: np.ndarray) -> dict:
    """Olofsson-style estimator for a reference sample stratified by map class.

    ``cm[reference, mapped]``; ``map_area[k]`` = mapped pixels of class k. Estimated proportion of
    area with map class i and reference class j is ``W_i * n_ji / n_i.`` (W_i = mapped area share).
    Returns area-weighted overall accuracy, user's (precision) and producer's (recall) accuracy.
    """
    cm = np.asarray(cm, dtype=float)
    w = np.asarray(map_area, dtype=float)
    w = w / w.sum()
    n_i = cm.sum(0)  # samples per map class
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (w * cm / n_i).T  # p[mapped i, reference j]; classes without samples -> NaN
        users = np.diag(p) / p.sum(1)
        producers = np.diag(p) / p.sum(0)
        f1 = 2 * users * producers / (users + producers)
    oa = float(np.nansum(np.diag(p)) / np.nansum(p)) if np.isfinite(p).any() else float("nan")
    r = lambda a: [None if not np.isfinite(v) else round(float(v), 4) for v in a]  # noqa: E731
    return {"area_weighted_accuracy": None if not np.isfinite(oa) else round(oa, 4),
            "area_weighted_precision": r(users), "area_weighted_recall": r(producers), "area_weighted_f1": r(f1)}


def _valid(*arrays: np.ndarray, nodata: int) -> np.ndarray:
    m = np.ones(arrays[0].shape, bool)
    for a in arrays:
        m &= a != nodata
    return m


def compare_maps(pred: np.ndarray, products: dict[str, np.ndarray], n: int, nodata: int) -> dict:
    """Pixel-wise agreement of the model with each product (already mapped to class ids).

    Also splits the pixels where WorldCover and Esri disagree by which of them the model sides with.
    """
    out: dict = {}
    for name, prod in products.items():
        m = _valid(pred, prod, nodata=nodata)
        cm = confusion(prod[m], pred[m], n)
        out[name] = {"pixels": int(m.sum()), "agreement": round(float(np.trace(cm) / max(cm.sum(), 1)), 4),
                     "confusion_matrix_product_vs_model": cm.tolist()}
    names = list(products)
    if len(names) == 2:
        a, b = (products[k] for k in names)
        m = _valid(pred, a, b, nodata=nodata)
        dis = m & (a != b)
        tot = max(int(m.sum()), 1)
        out["products_disagree"] = {
            "pixels": int(dis.sum()), "valid_pixels": tot, "share_of_valid": round(float(dis.sum() / tot), 4),
            f"model_matches_{names[0]}": int((dis & (pred == a)).sum()),
            f"model_matches_{names[1]}": int((dis & (pred == b)).sum()),
            "model_matches_neither": int((dis & (pred != a) & (pred != b)).sum())}
    return out


def merge_cms(items: list[list]) -> np.ndarray:
    return np.sum([np.asarray(i, dtype=np.int64) for i in items], axis=0)


# ---------------------------------------------------------------- independent test set

def load_test_polygons(path: Path, cfg: Config) -> list[tuple[dict, int, int]]:
    """(WGS84 geometry, id, class id) per feature; property ``class`` is a class name."""
    if cfg.hand_labels.path is not None and _same_location(path, cfg.hand_labels.path):
        raise ValueError("test set must not be the training hand-label file")
    by_name = {v: k for k, v in cfg.classes.names.items()}
    out, seen = [], set()
    for i, f in enumerate(json.loads(location(path).read_text()).get("features", [])):
        props = f.get("properties") or {}
        tid, cls = props.get("id"), props.get("class")
        if not isinstance(tid, int) or isinstance(tid, bool) or tid <= 0:
            raise ValueError(f"{path}: feature {i} needs a positive integer 'id', got {tid!r}")
        if tid in seen:
            raise ValueError(f"{path}: duplicate test id {tid}")
        if cls not in by_name:
            raise ValueError(f"{path}: feature id={tid} has class {cls!r}; allowed {sorted(by_name)}")
        seen.add(tid)
        out.append((f["geometry"], tid, by_name[cls]))
    return out


# ---------------------------------------------------------------- per-tile evaluation

def _read1(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(1)


def evaluate_tile(tile: str, year: int, cfg: Config, run: "Ref | str | Path", polys: list | None = None) -> dict:
    pred_ref = prediction_path(run, tile, year)
    if not pred_ref.exists():
        raise FileNotFoundError(f"{pred_ref} missing; run `predict --tiles {tile}` first")
    n, nodata = len(cfg.classes.names), cfg.classes.nodata
    with pred_ref.read() as pred_file:
        pred = _read1(pred_file)
        grid = grid_from_raster(pred_file)
    build_labels(tile, year, cfg)  # idempotent; guarantees the original-codes stack exists
    with label_codes_path(tile, year).read() as cp, rasterio.open(cp) as ds:
        codes = {"worldcover": ds.read(1), "esri": ds.read(2)}
    products = {k: map_codes(v, source_mapping(cfg, k), nodata) for k, v in codes.items()}
    consensus = combine(codes, cfg)  # pure weak labels: no hand overrides, no tree exclusion

    res: dict = {"tile": tile, "mapped_pixels": int((pred != nodata).sum())}
    m = _valid(pred, consensus, nodata=nodata)
    res["weak_labels"] = metrics_from_cm(confusion(consensus[m], pred[m], n))
    res["vs_products"] = compare_maps(pred, products, n, nodata)
    map_area = np.bincount(pred[pred != nodata], minlength=n)[:n]
    res["map_area_pixels"] = map_area.tolist()

    if polys:
        _, ref = rasterize_hand_labels(polys, grid, nodata)
        sets = {"model": pred, **products}
        independent: dict = {}
        for name, arr in sets.items():
            v = _valid(ref, arr, nodata=nodata)
            cm = confusion(ref[v], arr[v], n)
            independent[name] = {"pixels": int(v.sum()), "confusion_matrix": cm.tolist()}
        if independent["model"]["pixels"]:
            res["independent"] = independent
    return res


def _finalize_cm(cm: np.ndarray, area: np.ndarray | None = None) -> dict:
    out = metrics_from_cm(cm)
    if area is not None and cm.sum():
        out.update(area_weighted_metrics(cm, area))
    return out


def aggregate(per_tile: list[dict], n: int) -> dict:
    agg: dict = {}
    wl = [t["weak_labels"]["confusion_matrix"] for t in per_tile]
    agg["weak_labels"] = metrics_from_cm(merge_cms(wl))
    area = np.sum([t["map_area_pixels"] for t in per_tile], axis=0)
    agg["map_area_pixels"] = area.tolist()
    ind_tiles = [t["independent"] for t in per_tile if "independent" in t]
    if ind_tiles:
        agg["independent"] = {}
        for name in ind_tiles[0]:
            cm = merge_cms([i[name]["confusion_matrix"] for i in ind_tiles])
            # Only the model's map area is meaningful for weighting; product maps reuse it as a
            # stand-in so all three are scored on the same footing.
            agg["independent"][name] = _finalize_cm(cm, area)
    agg["vs_products"] = {}
    for name in per_tile[0]["vs_products"]:
        if name == "products_disagree":
            keys = [k for k in per_tile[0]["vs_products"][name]]
            d = {k: sum(t["vs_products"][name][k] for t in per_tile) for k in keys if k != "share_of_valid"}
            d["share_of_valid"] = round(d["pixels"] / max(d["valid_pixels"], 1), 4)
            agg["vs_products"][name] = d
        else:
            cm = merge_cms([t["vs_products"][name]["confusion_matrix_product_vs_model"] for t in per_tile])
            agg["vs_products"][name] = {"pixels": int(cm.sum()),
                                        "agreement": round(float(np.trace(cm) / max(cm.sum(), 1)), 4),
                                        "confusion_matrix_product_vs_model": cm.tolist()}
    return agg


# ---------------------------------------------------------------- report

def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def _cm_md(cm, names) -> list[str]:
    head = "| ref \\ map | " + " | ".join(names) + " |"
    rows = [head, "|---|" + "---:|" * len(names)]
    rows += [f"| {nm} | " + " | ".join(str(x) for x in row) + " |" for nm, row in zip(names, cm)]
    return rows


def _metrics_md(m: dict, names: list[str]) -> list[str]:
    lines = [f"Pixels: {m['n']:,} - accuracy {_fmt(m['accuracy'])} - macro F1 {_fmt(m['macro_f1'])}"
             + (f" - **area-weighted accuracy {_fmt(m['area_weighted_accuracy'])}**" if "area_weighted_accuracy" in m else ""),
             "", "| class | precision | recall | F1 |", "|---|---:|---:|---:|"]
    for i, nm in enumerate(names):
        lines.append(f"| {nm} | {_fmt(m['precision'][i])} | {_fmt(m['recall'][i])} | {_fmt(m['f1'][i])} |")
    return lines + [""] + _cm_md(m["confusion_matrix"], names) + [""]


def render_markdown(report: dict, names: list[str]) -> str:
    L = [f"# Evaluation - run `{report['run']}`", "",
         f"Year {report['year']}; tiles: {', '.join(report['tiles'])}. Class order: {', '.join(names)}.", ""]
    ind_note = ("Independent test set: " + (str(report["test_set"]) if report["test_set"] else "**not configured**"))
    L += [ind_note, ""]
    blocks = [("All held-out tiles", report["aggregate"])] + [(f"Tile {t['tile']}", t) for t in report["per_tile"]]
    for title, b in blocks:
        L += [f"## {title}", ""]
        if "independent" in b:
            L += ["### Independent hand-checked test set (separate from WorldCover/Esri metrics)", ""]
            for name, m in b["independent"].items():
                if "f1" not in m:
                    m = metrics_from_cm(m["confusion_matrix"])
                L += [f"**{name}**", ""] + _metrics_md(m, names)
        L += ["### Agreement with WorldCover/Esri consensus (weak labels, not truth)", ""]
        L += _metrics_md(b["weak_labels"], names)
        L += ["### Model vs. existing products", ""]
        for name, d in b["vs_products"].items():
            if name == "products_disagree":
                L.append("- WorldCover and Esri disagree on " + f"{d['share_of_valid']:.1%} of mapped pixels; model matches "
                         + ", ".join(f"{k.removeprefix('model_matches_')}: {v:,}" for k, v in d.items() if k.startswith("model_matches_")))
            else:
                L.append(f"- {name}: {d['agreement']:.1%} pixel agreement over {d['pixels']:,} pixels")
        L.append("")
    return "\n".join(L)


def evaluate(tiles: list[str], year: int, cfg: Config, run: "Ref | str | Path") -> Ref:
    run = resolve_run(run)
    rid = run_id(run)
    bad = set(tiles) - set(cfg.tiles.holdout)
    if bad:
        log.warning("evaluating non-held-out tiles %s (they may have been used in training)", sorted(bad))
    ts = cfg.evaluation.test_set
    if ts is not None and not location(ts).exists():
        raise FileNotFoundError(f"evaluation.test_set {ts} does not exist")
    polys = load_test_polygons(ts, cfg) if ts is not None else None
    if polys is None:
        log.warning("no independent test set configured; reporting weak-label agreement only")
    per_tile = []
    for i, tile in enumerate(tiles, 1):
        log.info("[%d/%d] evaluating %s", i, len(tiles), tile)
        per_tile.append(evaluate_tile(tile, year, cfg, rid, polys))
    if ts is not None and not any("independent" in t for t in per_tile):
        log.warning("test-set polygons cover none of the evaluated tiles")
    n = len(cfg.classes.names)
    names = [cfg.classes.names[k] for k in sorted(cfg.classes.names)]
    report = {"run": rid, "year": year, "tiles": tiles, "config_hash": cfg.hash(),
              "classes": {int(k): v for k, v in cfg.classes.names.items()},
              "test_set": str(ts).rstrip("/").rsplit("/", 1)[-1] if ts else None,  # a name, never a filesystem path
              "per_tile": per_tile, "aggregate": aggregate(per_tile, n)}
    out = run / "evaluation"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report, names))
    log.info("wrote %s", out / "report.md")
    return out / "report.md"
