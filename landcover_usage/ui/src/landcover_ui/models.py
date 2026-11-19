"""Trained-model discovery from run manifests.

Stage-1 runs (``kind: single_image``) are the models a job can use. A stage-2 run (``kind: builtup_stage2``)
is offered as the optional building refinement only when its manifest names the chosen stage-1 run as parent.
Class lists and refined output codes come from the manifests, never from code.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

REFINE_GATE_MACRO_F1 = 0.75   # the accuracy target the stage-2 model has to reach to stop being experimental


def runs_root() -> Path:
    return Path(os.environ.get("LANDCOVER_RUNS", "runs"))


def _read_json(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _created(manifest: dict, folder: Path) -> str:
    c = manifest.get("created")
    if isinstance(c, str) and c:
        return c
    return datetime.fromtimestamp(folder.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def _metrics(folder: Path) -> dict:
    cv = _read_json(folder / "cv_metrics.json") or {}
    return {"accuracy": cv.get("mean_accuracy"), "macro_f1": cv.get("mean_macro_f1")}


def _entry(folder: Path, manifest: dict) -> dict:
    return {"id": folder.name, "run": str(folder), "created": _created(manifest, folder),
            "year": manifest.get("year"), "classes": manifest.get("classes") or {},
            **_metrics(folder)}


def list_models(root: Path | None = None) -> list[dict]:
    """Stage-1 models, newest first; each carries its newest matching stage-2 refinement (or ``None``)."""
    root = Path(root) if root else runs_root()
    stage1, stage2 = [], []
    for mf in sorted(root.glob("*/manifest.json")):
        m = _read_json(mf)
        if not m:
            continue
        kind = m.get("kind")
        if kind == "single_image":
            stage1.append(_entry(mf.parent, m))
        elif kind == "builtup_stage2":
            e = _entry(mf.parent, m)
            e["parent"] = m.get("parent_run_name") or Path(str(m.get("parent_run", ""))).name
            e["output_codes"] = m.get("output_codes") or {}
            stage2.append(e)
    newest = lambda e: (e["created"], e["id"])    # noqa: E731
    stage2.sort(key=newest, reverse=True)
    out = []
    for e in sorted(stage1, key=newest, reverse=True):
        match = next((r for r in stage2 if r["parent"] == e["id"]), None)
        e["refinement"] = None if match is None else {
            "id": match["id"], "run": match["run"], "created": match["created"],
            "accuracy": match["accuracy"], "macro_f1": match["macro_f1"],
            "output_codes": match["output_codes"], "classes": match["classes"],
            "experimental": True,
            "gate_macro_f1": REFINE_GATE_MACRO_F1,
            "passed_gate": match["macro_f1"] is not None and match["macro_f1"] >= REFINE_GATE_MACRO_F1,
        }
        out.append(e)
    return out


def find_model(model_id: str, root: Path | None = None) -> dict | None:
    return next((m for m in list_models(root) if m["id"] == model_id), None)
