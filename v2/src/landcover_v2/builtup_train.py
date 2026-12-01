"""Stage-2 training: binary building (1) vs. other human-made (0), leave-one-tile-out CV, versioned run directory.

Reuses v1's backend, CV loop, tuning, metrics and run comparison; the model is the same gradient-boosting
backend with two classes. Tiles listed in ``tiles.holdout`` may be present in the sample table: they never
enter training or the CV folds, and the final model is scored on them separately (``cv_metrics["holdout"]``).
"""
from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from landcover.backends import get_backend
from landcover.config import Config
from landcover.paths import location
from landcover.train import Dataset, class_metrics, compare_runs, cross_validate, tune

from .builtup_config import BuiltupConfig
from .builtup_labels import BUILDING, OTHER
from .builtup_sample import sample_key
from .features import feature_names
from landcover.storage import Ref, as_ref

from landcover.runs import new_manifest, publish_run, read_manifest, resolve_run, run_id, staging_dir

from .paths import builtup_sample_table_path, new_builtup_run

log = logging.getLogger("landcover_v2.builtup_train")

KIND = "builtup_stage2"
PARENT_KINDS = ("single_image", "seasonal")   # stage-1 run kinds a stage-2 model can follow
OUT_BUILDING, OUT_OTHER = 4, 5   # class codes in the refined map (0-3 are the stage-1 codes)
CLASS_NAMES = {OTHER: "other_human_made", BUILDING: "building"}


def load_stage2_dataset(path: Path, bcfg: BuiltupConfig, cfg: Config) -> tuple[Dataset, Dataset | None]:
    """(training data, hold-out data or None). Hold-out tiles are split off by ``cfg.tiles.holdout``."""
    table = pq.read_table(path)
    feats = feature_names(bcfg.features.groups)
    missing = [f for f in feats if f not in table.column_names]
    if missing:
        raise ValueError(f"sample table lacks {len(missing)} configured features, e.g. {missing[:3]}")
    tiles = np.array(table["tile"].to_pylist())
    X = np.column_stack([table[f].to_numpy(zero_copy_only=False) for f in feats]).astype(np.float32)
    y = table["label"].to_numpy().astype(int)
    if not set(np.unique(y)) <= set(CLASS_NAMES):
        raise ValueError(f"stage-2 labels must be 0/1, found {sorted(set(np.unique(y)))}")
    held = np.isin(tiles, cfg.tiles.holdout)
    train = Dataset(X[~held], y[~held], tiles[~held], feats)
    return train, (Dataset(X[held], y[held], tiles[held], feats) if held.any() else None)


def check_parent(parent_run: "Ref | str") -> tuple[Ref, dict]:
    """Resolve and validate the stage-1 run this model will be chained after."""
    parent = resolve_run(parent_run)
    manifest = read_manifest(parent)
    if manifest.get("kind") not in PARENT_KINDS:
        raise ValueError(f"{parent} is not a v2 single-image or seasonal (stage-1) run (kind={manifest.get('kind')!r})")
    return parent, manifest


def holdout_metrics(model, ds: Dataset) -> dict:
    out = {}
    for tile in sorted(set(ds.tiles)):
        m = ds.tiles == tile
        out[tile] = class_metrics(ds.y[m], model.predict_proba(ds.X[m]).argmax(1), 2)
    return out


def threshold_report(y: np.ndarray, p: np.ndarray, tiles: np.ndarray) -> dict:
    """Sweep the P(building) cut-off over out-of-fold predictions. Informational: the shipped model still uses
    argmax (0.5); use the result to set ``prediction.building_min`` / ``other_max``."""
    def macro(yy, pp, t):
        return class_metrics(yy, (pp >= t).astype(int), 2)["macro_f1"]
    grid = np.round(np.arange(0.30, 0.71, 0.02), 2)
    per_tile = lambda t: float(np.mean([macro(y[tiles == k], p[tiles == k], t) for k in np.unique(tiles)]))  # noqa: E731
    mean_f1 = {float(t): per_tile(t) for t in grid}
    best = max(mean_f1, key=mean_f1.get)
    return {"best_threshold": best, "mean_tile_macro_f1_at_best": round(mean_f1[best], 4),
            "mean_tile_macro_f1_at_0.5": round(per_tile(0.5), 4),
            "pooled_macro_f1_at_best": round(macro(y, p, best), 4), "pooled_macro_f1_at_0.5": round(macro(y, p, 0.5), 4),
            "mean_tile_macro_f1_by_threshold": {str(k): round(v, 4) for k, v in mean_f1.items()}}


def _summary(cv: dict) -> dict:
    """Mean per-class precision / recall / F1 over the training-tile folds (tiles lacking a class are skipped)."""
    mean = lambda key, c: _nanmean([m[key][c] for m in cv["folds"].values()])  # noqa: E731
    return {CLASS_NAMES[c]: {k: mean(k, c) for k in ("precision", "recall", "f1")} for c in CLASS_NAMES}


def _nanmean(vals: list) -> float | None:
    v = [x for x in vals if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def train_stage2(year: int, cfg: Config, bcfg: BuiltupConfig, parent_run: "Ref | str",
                 samples: "Ref | Path | str | None" = None, baseline: "Ref | str | None" = None) -> Ref:
    ref = as_ref(samples) if samples else builtup_sample_table_path(year, sample_key(bcfg, cfg))
    if not ref.exists():
        raise FileNotFoundError(f"{ref} missing; run `builtup-sample` first")
    with ref.read() as local:
        return _train_stage2(year, cfg, bcfg, parent_run, local, baseline)


def _train_stage2(year: int, cfg: Config, bcfg: BuiltupConfig, parent_run: "Ref | str", samples: Path,
                  baseline: "Ref | str | None") -> Ref:
    parent_ref, parent = check_parent(parent_run)
    backend = get_backend(cfg.model.backend)
    ts = bcfg.evaluation.test_set
    if ts is not None and not location(ts).exists():
        raise FileNotFoundError(f"evaluation.test_set {ts} does not exist")
    ds, hold = load_stage2_dataset(samples, bcfg, cfg)
    if set(np.unique(ds.y)) != set(CLASS_NAMES):
        raise ValueError(f"need both classes in the training tiles, found {sorted(set(np.unique(ds.y)))}")
    train_tiles = sorted(set(ds.tiles))
    if len(train_tiles) < 2:
        raise ValueError("leave-one-tile-out CV needs at least 2 training tiles")
    log.info("training stage 2 (%s) on %d samples (%d building), %d features, %d tiles", backend.name, len(ds.y),
             int(ds.y.sum()), len(ds.features), len(train_tiles))

    cfg = cfg.model_copy(deep=True)
    cfg.model.params = {**cfg.model.params, **bcfg.model.params}
    if bcfg.model.n_trials is not None:
        cfg.model.tuning.n_trials = bcfg.model.n_trials
    user_params, trials = dict(cfg.model.params), None
    if cfg.model.tuning.n_trials > 0:
        user_params, trials = tune(ds, backend, cfg, 2)
    params = backend.full_params(user_params, 2, cfg.sampling.seed)
    cv = cross_validate(ds, backend, params, 2)
    oof = cv.pop("oof_proba")[:, BUILDING]
    thr = threshold_report(ds.y, oof, ds.tiles)
    log.info("F1-optimal building threshold: %.2f (pooled OOF macroF1 %.3f vs %.3f at 0.5; mean per-tile %.3f vs %.3f)",
             thr["best_threshold"], thr["pooled_macro_f1_at_best"], thr["pooled_macro_f1_at_0.5"],
             thr["mean_tile_macro_f1_at_best"], thr["mean_tile_macro_f1_at_0.5"])
    rounds = max(cv["best_iteration_median"], 1)
    model = backend.fit(params, ds.X, ds.y, rounds=rounds)
    cv = {"task": "binary", "classes": {str(k): v for k, v in CLASS_NAMES.items()}, **cv,
          "per_class_mean": _summary(cv), "threshold_report": thr, "holdout": holdout_metrics(model, hold) if hold is not None else {}}

    before = None
    if baseline is not None:
        base = resolve_run(baseline)
        before = (base / "cv_metrics.json").read_json()
    with staging_dir() as st:
        model_file = model.save(st)
        (st / "cv_metrics.json").write_text(json.dumps(cv, indent=2))
        if before is not None:
            (st / "comparison.json").write_text(json.dumps({"baseline": run_id(base), **compare_runs(before, cv)}, indent=2))
        if trials is not None:
            (st / "tuning_trials.json").write_text(json.dumps(trials, indent=2))
        gain, split = model.importance()
        order = np.argsort(-gain)
        (st / "feature_importance.csv").write_text(
            "feature,gain,split\n" + "\n".join(f"{ds.features[i]},{gain[i]:.4f},{int(split[i])}" for i in order))
        manifest = new_manifest(
            kind=KIND, backend=backend.name, model_file=model_file, features=ds.features,
            classes={str(k): v for k, v in CLASS_NAMES.items()}, positive_class=BUILDING,
            output_codes={"building": OUT_BUILDING, "other_human_made": OUT_OTHER},
            parent_run=run_id(parent_ref), parent_kind=parent["kind"], parent_config_hash=parent.get("config_hash"),
            overture_release=bcfg.overture.release,
            label_fingerprint=bcfg.label_fingerprint(), sample_fingerprint=bcfg.sample_fingerprint(),
            thresholds={"labels": bcfg.labels.model_dump(), "bare_soil": bcfg.bare_soil.model_dump()},
            feature_groups=list(bcfg.features.groups),
            config_hash=cfg.hash(), year=year, train_tiles=train_tiles,
            holdout_tiles=sorted(set(hold.tiles)) if hold is not None else [],
            test_set=str(ts).rstrip("/").rsplit("/", 1)[-1] if ts is not None else None,  # a name, never a filesystem path
            sample_table=samples.name, n_samples=int(len(ds.y)), n_rounds=rounds,
            params=params, tuned=trials is not None,
            versions={backend.name: backend.version(), "numpy": np.__version__,
                      "python": platform.python_version()},
            created=datetime.now(timezone.utc).isoformat())
        run = new_builtup_run(bcfg.sample_fingerprint())
        publish_run(run, st, manifest)
    log.info("stage-2 run written to %s (CV mean macroF1=%.3f)", run, cv["mean_macro_f1"])
    return run
