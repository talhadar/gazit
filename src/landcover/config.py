"""Versioned YAML config: loading, validation and a stable hash."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

TILE_RE = re.compile(r"^\d{2}[C-HJ-NP-X][A-HJ-NP-Z]{2}$")


def validate_tile(tile: str) -> str:
    if not TILE_RE.match(tile):
        raise ValueError(f"invalid MGRS tile code: {tile!r}")
    return tile


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tiles(_Strict):
    train: list[str]
    holdout: list[str]

    @field_validator("train", "holdout")
    @classmethod
    def _tiles(cls, v: list[str]) -> list[str]:
        return [validate_tile(t) for t in v]

    @model_validator(mode="after")
    def _disjoint(self) -> "Tiles":
        overlap = set(self.train) & set(self.holdout)
        if overlap:
            raise ValueError(f"tiles in both train and holdout: {sorted(overlap)}")
        return self


class Compositing(_Strict):
    scl_bad: list[int]
    scl_valid: list[int]
    dilate_classes: list[int]
    dilation_px_20m: int

    @model_validator(mode="after")
    def _check(self) -> "Compositing":
        if set(self.scl_bad) & set(self.scl_valid):
            raise ValueError("scl_bad and scl_valid overlap")
        if not set(self.dilate_classes) <= set(self.scl_bad):
            raise ValueError("dilate_classes must be a subset of scl_bad")
        if self.dilation_px_20m < 0:
            raise ValueError("dilation_px_20m must be >= 0")
        return self


class Classes(_Strict):
    names: dict[int, str]
    nodata: int
    worldcover: dict[str, list[int]]
    esri: dict[str, list[int]]

    @model_validator(mode="after")
    def _check(self) -> "Classes":
        if self.nodata in self.names:
            raise ValueError("nodata code collides with a class code")
        known = set(self.names.values())
        for src in (self.worldcover, self.esri):
            if not set(src) <= known:
                raise ValueError(f"mapping references unknown classes: {set(src) - known}")
        return self


class HandLabels(_Strict):
    """User-supplied polygons (GeoJSON, WGS84) that override the weak labels.

    Each feature needs integer ``id`` (> 0, unique) and string ``kind`` (a key of ``kinds``).
    Where polygons overlap, the later feature wins.
    """
    path: str | None = None  # local path or s3:// URI; None disables hand labels
    kinds: dict[str, str] = {"greenhouse": "agricultural", "orchard": "agricultural"}


class AgriContext(_Strict):
    """Tree pixels near cropland / built-up are not valid "other" training pixels (orchard != other)."""
    radius_m: float = 0  # 0 disables
    tree_codes: dict[str, list[int]] = {"worldcover": [10], "esri": [2]}
    context_classes: list[str] = ["agricultural", "human_made"]

    @field_validator("radius_m")
    @classmethod
    def _nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("radius_m must be >= 0")
        return v

    @field_validator("tree_codes")
    @classmethod
    def _sources(cls, v: dict[str, list[int]]) -> dict[str, list[int]]:
        if not set(v) <= {"worldcover", "esri"}:
            raise ValueError("tree_codes keys must be label sources (worldcover, esri)")
        return v


class Features(_Strict):
    groups: list[str]


class Sampling(_Strict):
    per_class_per_tile: int
    seed: int
    # Share of each class quota reserved for hand-labelled pixels (when available).
    hand_label_share: float = 0.0

    @field_validator("hand_label_share")
    @classmethod
    def _share(cls, v: float) -> float:
        if not 0 <= v <= 1:
            raise ValueError("hand_label_share must be in [0, 1]")
        return v

    @field_validator("per_class_per_tile")
    @classmethod
    def _pos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("per_class_per_tile must be > 0")
        return v


class Tuning(_Strict):
    n_trials: int = 0  # 0 disables Optuna tuning
    seed: int = 42
    max_rows: int = 0  # >0: Optuna search uses a stratified random subsample of this size (final CV/fit use all rows)

    @field_validator("n_trials", "max_rows")
    @classmethod
    def _nonneg(cls, v: int) -> int:
        if v < 0:
            raise ValueError("n_trials and max_rows must be >= 0")
        return v


class Model(_Strict):
    backend: str = "lightgbm"
    params: dict[str, Any] = {}
    tuning: Tuning = Tuning()

    @field_validator("backend")
    @classmethod
    def _backend(cls, v: str) -> str:
        if v not in {"lightgbm", "xgboost"}:
            raise ValueError("backend must be 'lightgbm' or 'xgboost'")
        return v


class Evaluation(_Strict):
    """Independent hand-checked test set (GeoJSON, WGS84): features need a positive integer ``id``
    and a ``class`` property naming a class. Must not be the training hand-label file."""
    test_set: str | None = None  # local path or s3:// URI. None: only the WorldCover/Esri-derived metrics are reported


class Seasonal(_Strict):
    """Settings of the seasonal stage-1 model (anchor month M plus lags M-k). Part of the sample fingerprint.

    Training uses only each tile's 4 phase composites, three months apart, so every lag offset must be a
    multiple of 3 (3, 6 or 9) and distinct."""
    lag_offsets: list[int] = [3, 6, 9]
    phase_seed: int = 42
    lag_dropout: float = 0.1   # share of training samples with one random lag's features blanked (NaN)

    @field_validator("lag_dropout")
    @classmethod
    def _dropout(cls, v: float) -> float:
        if not 0 <= v < 1:
            raise ValueError("lag_dropout must be in [0, 1)")
        return v

    @field_validator("lag_offsets")
    @classmethod
    def _offsets(cls, v: list[int]) -> list[int]:
        if not v or len(set(v)) != len(v):
            raise ValueError("lag_offsets must be non-empty and unique")
        if any(o not in (3, 6, 9) for o in v):
            raise ValueError("lag_offsets must come from 3, 6, 9 (training uses 4 composites three months apart)")
        return v


class Config(_Strict):
    year: int
    tiles: Tiles
    compositing: Compositing
    classes: Classes
    features: Features
    sampling: Sampling
    model: Model
    hand_labels: HandLabels = HandLabels()
    agri_context: AgriContext = AgriContext()
    evaluation: Evaluation = Evaluation()
    seasonal: Seasonal | None = None   # set: a seasonal stage-1 config (absent in every single-image config)

    @field_validator("year")
    @classmethod
    def _year(cls, v: int) -> int:
        if not 2015 <= v <= 2100:
            raise ValueError("year out of range")
        return v

    @model_validator(mode="after")
    def _label_refs(self) -> "Config":
        known = set(self.classes.names.values())
        bad = (set(self.hand_labels.kinds.values()) | set(self.agri_context.context_classes)) - known
        if bad:
            raise ValueError(f"hand_labels/agri_context reference unknown classes: {sorted(bad)}")
        ts, hl = self.evaluation.test_set, self.hand_labels.path
        if ts is not None and hl is not None and _same_location(ts, hl):
            raise ValueError("evaluation.test_set must differ from hand_labels.path (independence)")
        return self

    def hash(self) -> str:
        """Stable short hash of the config content (key order independent)."""
        # evaluation settings do not influence the trained model, so they stay out of the hash
        # (an absent ``seasonal`` section stays out too, so single-image hashes are unchanged)
        skip = {"evaluation"} | (set() if self.seasonal else {"seasonal"})
        payload = json.dumps(self.model_dump(mode="json", exclude=skip), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _same_location(a: str | Path, b: str | Path) -> bool:
    a, b = str(a), str(b)
    if a.startswith("s3://") or b.startswith("s3://"):
        return a.rstrip("/") == b.rstrip("/")
    return Path(a).resolve() == Path(b).resolve()


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
