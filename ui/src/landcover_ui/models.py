"""Trained-model discovery from run manifests.

Stage-1 runs (``kind: single_image``, or ``seasonal`` once it passed acceptance) are the models a job can use. A stage-2 run (``kind: builtup_stage2``)
is offered as the optional building refinement only when its manifest names the chosen stage-1 run as parent.
Class lists and refined output codes come from the manifests, never from code.
"""
from __future__ import annotations

from datetime import datetime, timezone

from landcover.paths import artifact
from landcover.runs import MANIFEST, MANIFEST_VERSION
from landcover.storage import Ref

REFINE_GATE_MACRO_F1 = 0.75   # the accuracy target the stage-2 model has to reach to stop being experimental


def _read_json(ref: Ref) -> dict | None:
    try:
        obj = ref.read_json()
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _created(manifest: dict, folder: Ref) -> str:
    c = manifest.get("created")
    return c if isinstance(c, str) else ""


def _metrics(folder: Ref) -> dict:
    cv = _read_json(folder / "cv_metrics.json") or {}
    return {"accuracy": cv.get("mean_accuracy"), "macro_f1": cv.get("mean_macro_f1")}


def _accepted(folder: Ref) -> bool:
    """A seasonal run is offered only after it passed the acceptance checks recorded in its ``comparison.json``."""
    comparison = _read_json(folder / "comparison.json") or {}
    return (comparison.get("acceptance") or {}).get("pass") is True


def _entry(folder: Ref, manifest: dict) -> dict:
    """``run`` is the run id: portable across machines and storage backends. ``lag_offsets`` is set for a seasonal
    model (a job then also needs the composites that many months earlier), ``None`` for a single-image one."""
    kind = manifest.get("kind")
    seasonal = kind == "seasonal"
    return {"id": folder.name, "run": folder.name, "created": _created(manifest, folder),
            "kind": kind if kind in ("seasonal", "yearly") else "single_image",
            "lag_offsets": [int(k) for k in manifest.get("lag_offsets") or []] if seasonal else None,
            "year": manifest.get("year"), "classes": manifest.get("classes") or {},
            **_metrics(folder)}


def list_models() -> list[dict]:
    """Stage-1 models, newest first; each carries its newest matching stage-2 refinement (or ``None``).
    Runs with an old path-based manifest are not offered."""
    stage1, stage2 = [], []
    for folder in sorted(artifact("runs").list(delimiter=True).prefixes, key=lambda r: r.name):
        m = _read_json(folder / MANIFEST)
        if not m or m.get("manifest_version") != MANIFEST_VERSION:
            continue
        kind = m.get("kind")
        if kind in ("single_image", "yearly") or (kind == "seasonal" and m.get("lag_offsets") and _accepted(folder)):
            stage1.append(_entry(folder, m))
        elif kind == "builtup_stage2":
            e = _entry(folder, m)
            e["parent"] = m.get("parent_run")
            e["parents"] = [m.get("parent_run"), *(m.get("compatible_parents") or [])]
            e["output_codes"] = m.get("output_codes") or {}
            stage2.append(e)
    newest = lambda e: (e["created"], e["id"])    # noqa: E731
    stage2.sort(key=newest, reverse=True)
    out = []
    for e in sorted(stage1, key=newest, reverse=True):
        match = next((r for r in stage2 if e["id"] in r["parents"]), None)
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


def latest_model() -> dict | None:
    """The model every new job uses: the newest stage-1 run, with its own newest stage-2 child when one exists
    (``refinement`` is ``None`` otherwise: never an older model's refinement, never an older model)."""
    return next(iter(list_models()), None)
