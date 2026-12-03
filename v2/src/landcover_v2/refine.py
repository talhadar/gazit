"""Refined prediction: stage 1 (4 classes) chained with stage 2 (building vs. other human-made).

Stage 2 runs only on pixels stage 1 calls human_made. With P = P(building):
  P >= building_min -> 4 building;  P <= other_max -> 5 other_human_made;  otherwise 2 (human_made, undetermined).
"Built-up" in the refined map is codes 2, 4 and 5 together. A building-probability raster (0-100, nodata where
stage 2 did not run) is written beside the class map, so thresholds can be retuned without re-predicting.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from landcover.backends import get_backend
from landcover.config import Config
from landcover.predict import COLORMAP, _write_cog, confidence_from_proba  # noqa: F401
from landcover.runs import model_dir, read_manifest, resolve_run, run_id
from landcover.storage import Ref, as_ref

from .builtup_config import BuiltupConfig, Prediction
from .builtup_train import KIND, OUT_BUILDING, OUT_OTHER
from .features import QUALITY_NODATA, compute_window, feature_names, required_halo
from .paths import refined_predictions_dir
from .predict import BLOCK, infer_month, predict_image
from .raster import read_padded

log = logging.getLogger("landcover_v2.refine")

HUMAN_MADE = "human_made"
REFINED_COLORS = {OUT_BUILDING: (150, 20, 20, 255), OUT_OTHER: (240, 140, 60, 255)}


def refined_colormap(codes: dict[str, int] | None = None) -> dict:
    """The stage-1 colour map plus colours for the new classes (codes read from the stage-2 manifest)."""
    cm = dict(COLORMAP)
    codes = codes or {"building": OUT_BUILDING, "other_human_made": OUT_OTHER}
    cm[codes["building"]] = REFINED_COLORS[OUT_BUILDING]
    cm[codes["other_human_made"]] = REFINED_COLORS[OUT_OTHER]
    return cm


def check_refine_manifest(stage2: dict, stage1: dict, stage1_run: "Ref | str", cfg: Config) -> None:
    """Refuse a stage-2 model that was not trained to follow this stage-1 run."""
    if stage2.get("kind") != KIND:
        raise ValueError(f"--refine-run is not a stage-2 run (kind={stage2.get('kind')!r}, expected {KIND!r})")
    # stage 2 only sees the anchor composite and the pixels stage 1 calls human-made, so a manifest may name
    # further stage-1 runs it is known to work with (same class mapping); the config hash is checked for its own parent only
    own = stage2.get("parent_run") == run_id(stage1_run)
    if not own and run_id(stage1_run) not in (stage2.get("compatible_parents") or []):
        raise ValueError(f"stage-2 model was trained for parent run {stage2.get('parent_run')!r}, "
                         f"not {run_id(stage1_run)!r}; refusing to chain them")
    if own and stage2.get("parent_config_hash") != stage1.get("config_hash"):
        raise ValueError("stage-2 parent config hash does not match the stage-1 run; refusing to chain them")
    if "single_temporal" in stage2["feature_groups"]:
        raise NotImplementedError("single_temporal features need all 12 composites at inference; "
                                  "refined prediction supports single-image feature groups only (for now)")
    if stage2["features"] != feature_names(stage2["feature_groups"]):
        raise ValueError("stage-2 manifest features do not match its feature groups")
    codes = set(stage2.get("output_codes", {}).values()) | set(cfg.classes.names)
    if len(codes) != len(cfg.classes.names) + len(stage2.get("output_codes", {})):
        raise ValueError("stage-2 output codes collide with the stage-1 class codes")


def refine_codes(p_building: np.ndarray, rule: Prediction, hm_code: int, building_code: int = OUT_BUILDING,
                 other_code: int = OUT_OTHER) -> np.ndarray:
    """P(building) -> uint8 class codes: building / other_human_made / undetermined (``hm_code``)."""
    out = np.full(p_building.shape, hm_code, np.uint8)
    out[p_building <= rule.other_max] = other_code
    out[p_building >= rule.building_min] = building_code  # applied last: a degenerate band resolves to building
    return out


def refine_image(image: Path, cfg: Config, bcfg: BuiltupConfig, run: "Ref | str | Path",
                 refine_run: "Ref | str | Path", month: int | None = None,
                 window: tuple[int, int, int, int] | None = None,
                 out_dir: "Ref | Path | str | None" = None, workers: int | None = None, block: int = BLOCK,
                 force: bool = False, confidence: str | None = None, classes_only: bool = False,
                 lags: "list[Path] | None" = None) -> Ref:
    """Stage 1 then stage 2 on one monthly composite (or a window of it). Returns the refined class GeoTIFF
    (default ``predictions/<refine_run_id>/refined/``; the stage-1 map goes to ``predictions/<run_id>/single/``
    or, for a seasonal stage-1 run, ``seasonal/``).

    A seasonal stage-1 run needs the anchor's ``lags`` (stage 1 uses them; stage 2 only sees the anchor) and the
    sidecar records the lag months used. Lags with a single-image run, or none with a seasonal one, are refused."""
    image, run, refine_run = Path(image), resolve_run(run), resolve_run(refine_run)
    month = month or infer_month(image)
    if month is None:
        raise ValueError(f"cannot infer the month from {image.name!r}; pass month explicitly")
    stage1, stage2 = read_manifest(run), read_manifest(refine_run)
    check_refine_manifest(stage2, stage1, run, cfg)  # before any prediction work
    if lags and stage1.get("kind") != "seasonal":
        raise ValueError("lag images given, but the stage-1 run is not a seasonal model; omit the lags")
    if stage1.get("kind") == "seasonal" and not lags:
        raise ValueError("the stage-1 run is a seasonal model: give the anchor's lag composites (--lags)")
    codes = stage2.get("output_codes") or {"building": OUT_BUILDING, "other_human_made": OUT_OTHER}
    hm_code = {v: k for k, v in cfg.classes.names.items()}[HUMAN_MADE]

    s1_path = predict_image(image, cfg, run, month=month, window=window, out_dir=out_dir, workers=workers,
                            block=block, force=force, confidence=confidence, classes_only=classes_only,
                            lags=lags)
    out_dir = as_ref(out_dir) if out_dir else refined_predictions_dir(refine_run)
    out = out_dir / s1_path.name.replace("_class", "_refined_class")
    proba_p = out.sibling(out.name.replace("_refined_class", "_building_proba"))
    man_p = out.sibling(out.name.replace("_class.tif", ".json"))
    if out.exists() and proba_p.exists() and man_p.exists() and not force:
        log.info("%s: refined prediction exists, skipping", out.name)
        return out

    with s1_path.read() as s1_local, rasterio.open(s1_local) as ds:
        s1 = ds.read(1)
        profile = dict(driver="GTiff", dtype="uint8", height=ds.height, width=ds.width, crs=ds.crs,
                       transform=ds.transform, nodata=cfg.classes.nodata, tiled=True, blockxsize=512,
                       blockysize=512, compress="deflate")
    with model_dir(refine_run, stage2["model_file"]) as mdir, rasterio.open(image) as src:
        col, row = (window[0], window[1]) if window else (0, 0)
        groups, halo = list(stage2["feature_groups"]), required_halo(stage2["feature_groups"])
        model = get_backend(stage2["backend"]).load(mdir, stage2["model_file"], n_threads=0)
        nodata = cfg.classes.nodata
        refined, proba = s1.copy(), np.full(s1.shape, nodata, np.uint8)
        n_hm = 0
        for r0 in range(0, s1.shape[0], block):
            for c0 in range(0, s1.shape[1], block):
                h, w = min(block, s1.shape[0] - r0), min(block, s1.shape[1] - c0)
                todo = s1[r0:r0 + h, c0:c0 + w] == hm_code
                if not todo.any():
                    continue  # stage 2 is never evaluated away from stage-1 human_made
                arr = read_padded(src, row + r0 - halo, col + c0 - halo, h + 2 * halo, w + 2 * halo)
                _, feats = compute_window(arr, month, groups)
                if halo:
                    feats, arr = feats[halo:-halo, halo:-halo], arr[:, halo:-halo, halo:-halo]
                use = todo & (arr[6] < QUALITY_NODATA)
                if not use.any():
                    continue
                p = model.predict_proba(feats[use])[:, 1]
                # probabilities are stored as whole percent, so thresholds apply to the same rounded values
                pct = np.rint(p * 100).astype(np.uint8)
                n_hm += int(use.sum())
                sub = refined[r0:r0 + h, c0:c0 + w]
                sub[use] = refine_codes(pct / 100.0, bcfg.prediction, hm_code, codes["building"],
                                        codes["other_human_made"])
                proba[r0:r0 + h, c0:c0 + w][use] = pct
    log.info("%s: stage 2 evaluated on %d human_made pixels", image.name, n_hm)

    _write_cog(proba_p, proba, profile)
    _write_cog(out, refined, profile, refined_colormap(codes))
    seasonal_meta = {}
    if lags:  # lag months actually used, as recorded beside the seasonal stage-1 map
        s1_meta = s1_path.sibling(s1_path.name.replace("_class.tif", ".json")).read_json()
        seasonal_meta = {"model_kind": "seasonal", **{k: s1_meta[k] for k in ("lag_offsets", "lag_images", "lag_months")}}
    names = {str(k): v for k, v in cfg.classes.names.items()}
    names[str(codes["building"])] = "building"
    names[str(codes["other_human_made"])] = "other_human_made"
    man_p.write_json({
        "kind": "refined_prediction", "class_map": out.name, "building_proba": proba_p.name,
        "classes": names, "builtup_codes": [hm_code, codes["building"], codes["other_human_made"]],
        "undetermined_code": hm_code, "nodata": nodata,
        "thresholds": bcfg.prediction.model_dump(), "stage1_run": run_id(run), "stage2_run": run_id(refine_run),
        "overture_release": stage2.get("overture_release"), "image": image.name, "month": month,
        "window": list(window) if window else None, **seasonal_meta,
        "colormap": {str(k): list(v) for k, v in refined_colormap(codes).items()},
        "created": datetime.now(timezone.utc).isoformat()}, indent=2)  # last: marks the set complete
    log.info("wrote %s", out)
    return out
