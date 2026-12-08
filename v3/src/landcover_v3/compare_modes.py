"""Side-by-side comparison of the single, seasonal and yearly modes on identical holdout pixels.

Each mode is given by a trained run. For every holdout tile-month only the pixels that have a class label and a
prediction from *every* compared mode are scored, so a mode that cannot predict a pixel (missing anchor, too few valid
months) removes it for all modes. Per tile and pooled over the tiles: per-class precision / recall / F1 and macro-F1
of each mode.

A non-single mode is flagged ``no_gain`` unless it beats single on agricultural precision (strictly) without losing
macro-F1 (``>=`` single), judged on the pooled pixels. If either number is missing (agricultural insufficient or absent,
no macro-F1) the verdict is ``insufficient``; otherwise ``gain``.
"""
from __future__ import annotations

import logging

import numpy as np

from .compare_v2 import _v3_prediction
from .config import Config
from .evaluate import NAMES, N, _f, _summary, confusion
from .features import MODES
from .paths import artifact, composite_path, composite_water_path
from .report import insufficient_classes, tile_class_counts
from .runs import resolve_run
from .storage import Ref
from .water import monthly_labels

log = logging.getLogger("landcover_v3.compare_modes")
BASE = "single"


def comparison_path(runs: dict[str, str], suffix: str = ".json") -> Ref:
    name = "__".join(f"{m}-{runs[m]}" for m in MODES if m in runs)
    return artifact("runs", f"mode-comparison/{name}{suffix}")


def verdicts(overall: dict[str, dict]) -> dict[str, dict]:
    """``gain`` / ``no_gain`` / ``insufficient`` of every non-single mode against single, on the pooled metrics."""
    base = overall[BASE]
    out = {}
    for mode, s in overall.items():
        if mode == BASE:
            continue
        ap = {k: v["classes"]["agricultural"].get("precision") if v["classes"]["agricultural"]["status"] == "ok" else None
              for k, v in (("base", base), ("mode", s))}
        mf = {"base": base["macro_f1"], "mode": s["macro_f1"]}
        if None in ap.values() or None in mf.values():
            status = "insufficient"
        else:
            status = "gain" if ap["mode"] > ap["base"] and mf["mode"] >= mf["base"] else "no_gain"
        out[mode] = {"status": status, "agri_precision": ap, "macro_f1": mf}
    return out


def compare_modes(cfg: Config, runs: dict[str, Ref | str], tiles: list[str] | None = None) -> dict:
    if BASE not in runs:
        raise ValueError("the comparison needs a single-mode run to compare against")
    bad_modes = [m for m in runs if m not in MODES]
    if bad_modes:
        raise ValueError(f"unknown modes {bad_modes}; known: {list(MODES)}")
    resolved = {m: resolve_run(r) for m, r in runs.items()}
    tiles = tiles or cfg.tiles.holdout
    bad = [t for t in tiles if t not in cfg.tiles.holdout]
    if bad:
        raise ValueError(f"only holdout tiles are compared, not {bad}")
    modes = [m for m in MODES if m in resolved]
    pooled = {m: np.zeros((N, N), np.int64) for m in modes}
    pooled_insuff = None
    report_tiles = {}
    for tile in tiles:
        have = [(y, m) for y, m in cfg.window.months()
                if composite_path(tile, y, m).exists() and composite_water_path(tile, y, m).exists()]
        if not have:
            raise FileNotFoundError(f"{tile}: no composites with water sidecars; run `composites build`")
        insuff = insufficient_classes(tile_class_counts(cfg, tile), cfg.labels.min_class_pixels)
        total = {m: np.zeros((N, N), np.int64) for m in modes}
        for y, mo in have:
            label = monthly_labels(cfg, tile, y, mo)
            preds = {m: _v3_prediction(resolved[m], m, tile, y, mo) for m in modes}
            ok = label < N
            for p in preds.values():
                ok &= p < N
            masked = np.where(ok, label, 255)
            for m in modes:
                total[m] += confusion(masked, preds[m])
            log.info("%s %d-%02d compared on %d px", tile, y, mo, ok.sum())
        report_tiles[tile] = {"insufficient": insuff,
                              "modes": {m: _summary(total[m], insuff) for m in modes},
                              "missing_months": [f"{y}-{m:02d}" for y, m in cfg.window.months() if (y, m) not in have]}
        report_tiles[tile]["verdicts"] = verdicts(report_tiles[tile]["modes"])
        for m in modes:
            pooled[m] += total[m]
        pooled_insuff = insuff if pooled_insuff is None else [c for c in pooled_insuff if c in insuff]
    overall = {m: _summary(pooled[m], pooled_insuff or []) for m in modes}
    rep = {"runs": {m: resolved[m].name for m in modes}, "modes": modes, "classes": NAMES,
           "tiles": report_tiles, "overall": overall, "verdicts": verdicts(overall)}
    names = {m: resolved[m].name for m in modes}
    comparison_path(names, ".json").write_json(rep, indent=2)
    comparison_path(names, ".md").write_text(render_markdown(rep))
    return rep


def _table(modes: list[str], summaries: dict[str, dict]) -> list[str]:
    lines = ["| class | " + " | ".join(f"{m} P / R / F1" for m in modes) + " | support |",
             "|---|" + "---|" * (len(modes) + 1)]
    for name in NAMES:
        cells = [summaries[m]["classes"][name] for m in modes]
        if any(c["status"] == "insufficient" for c in cells):
            lines.append(f"| {name} | " + " | ".join("insufficient" for _ in modes) + " | |")
        else:
            lines.append(f"| {name} | " + " | ".join(f"{_f(c['precision'])} / {_f(c['recall'])} / {_f(c['f1'])}" for c in cells)
                         + f" | {cells[0]['support']} |")
    lines.append("| macro-F1 | " + " | ".join(_f(summaries[m]["macro_f1"]) for m in modes) + " | |")
    return lines


def _verdict_lines(v: dict[str, dict]) -> list[str]:
    return [f"- **{m}**: {'NO GAIN' if x['status'] == 'no_gain' else x['status']} vs single "
            f"(agricultural precision {_f(x['agri_precision']['mode'])} vs {_f(x['agri_precision']['base'])}, "
            f"macro-F1 {_f(x['macro_f1']['mode'])} vs {_f(x['macro_f1']['base'])})" for m, x in v.items()]


def render_markdown(rep: dict) -> str:
    modes = rep["modes"]
    lines = ["# Mode comparison on identical holdout pixels", "",
             "Runs: " + ", ".join(f"{m} `{r}`" for m, r in rep["runs"].items()) + ".",
             "A mode is `no gain` unless it beats single on agricultural precision without losing macro-F1.", ""]
    for tile, t in rep["tiles"].items():
        lines += [f"## {tile}", "", f"Compared pixels {t['modes'][modes[0]]['scored_px']}"]
        if t["missing_months"]:
            lines.append(f"Missing months (not scored): {', '.join(t['missing_months'])}")
        lines += [""] + _table(modes, t["modes"]) + [""] + _verdict_lines(t["verdicts"]) + [""]
    lines += ["## All holdout tiles (verdict)", "", f"Compared pixels {rep['overall'][modes[0]]['scored_px']}", ""]
    lines += _table(modes, rep["overall"]) + [""] + _verdict_lines(rep["verdicts"]) + [""]
    return "\n".join(lines)
