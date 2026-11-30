"""Stage-2 config (separate file from the stage-1 config, so stage-1 hashes are unaffected)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Overture(_Strict):
    release: str


class Roads(_Strict):
    buffer_m: dict[str, float]
    rail_buffer_m: float = 6

    @model_validator(mode="after")
    def _nonneg(self) -> "Roads":
        if min([*self.buffer_m.values(), self.rail_buffer_m]) < 0:
            raise ValueError("buffer widths must be >= 0")
        return self


class Infrastructure(_Strict):
    land_use_classes: list[str]


class LabelRules(_Strict):
    building_min_fraction: float = 0.5
    other_max_fraction: float = 0.1
    supersample: int = 4

    @model_validator(mode="after")
    def _check(self) -> "LabelRules":
        if not 0 < self.other_max_fraction <= self.building_min_fraction <= 1:
            raise ValueError("need 0 < other_max_fraction <= building_min_fraction <= 1")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        return self


class BareSoil(_Strict):
    """A 2021 pixel is bare-soil-like when NDVI <= ndvi_max AND NDBI <= ndbi_max; building labels there are
    dropped (new construction on open land would otherwise teach "sand is a roof"). ``enabled: false`` turns
    the filter off. The defaults are uncalibrated starting points: check the logged drop rate per tile."""
    enabled: bool = True
    ndvi_max: float = 0.10
    ndbi_max: float = 0.10


class Sampling(_Strict):
    per_class_per_tile: int = 20000   # split evenly over the 12 months, as in stage 1
    seed: int = 42

    @model_validator(mode="after")
    def _pos(self) -> "Sampling":
        if self.per_class_per_tile <= 0:
            raise ValueError("per_class_per_tile must be > 0")
        return self


class Features(_Strict):
    groups: list[str] = ["single_bands", "single_spatial", "single_month"]


class Evaluation(_Strict):
    """Independent test-set hook (kept for a future hand-labelled set; none is produced in this scope).
    Never affects label or sample fingerprints."""
    test_set: str | None = None  # local path or s3:// URI


class Prediction(_Strict):
    """Refined-prediction thresholds on P(building): >= building_min -> building (4), <= other_max -> other
    human-made (5), in between -> undetermined human_made (2). Never affects label or sample fingerprints."""
    building_min: float = 0.6
    other_max: float = 0.4

    @model_validator(mode="after")
    def _check(self) -> "Prediction":
        if not 0 <= self.other_max <= self.building_min <= 1:
            raise ValueError("need 0 <= other_max <= building_min <= 1")
        return self


class Model(_Strict):
    """Stage-2-only overrides of the shared ``model`` section (so stage-1 hashes stay untouched).
    ``params`` are merged over the stage-1 params; ``n_trials`` (if set) overrides the Optuna trial count."""
    params: dict = {}
    n_trials: int | None = None


# Sections that do not shape the label rasters (changing them never rebuilds labels).
_SAMPLE_ONLY = {"bare_soil", "sampling", "features"}
# Sections that shape neither labels nor the sample table.
_NEITHER = {"evaluation", "prediction", "model"}


class BuiltupConfig(_Strict):
    overture: Overture
    roads: Roads
    infrastructure: Infrastructure
    labels: LabelRules = LabelRules()
    bare_soil: BareSoil = BareSoil()
    sampling: Sampling = Sampling()
    features: Features = Features()
    evaluation: Evaluation = Evaluation()
    prediction: Prediction = Prediction()
    model: Model = Model()

    def label_fingerprint(self) -> str:
        """Everything that shapes the label raster; includes the Overture release."""
        payload = json.dumps(self.model_dump(mode="json", exclude=_SAMPLE_ONLY | _NEITHER), sort_keys=True,
                             separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def sample_fingerprint(self) -> str:
        """Everything that shapes the stage-2 sample table (labels, bare-soil filter, sampling, features)."""
        payload = json.dumps({"labels": self.label_fingerprint(), **self.model_dump(mode="json", include=_SAMPLE_ONLY)},
                             sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_builtup_config(path: str | Path) -> BuiltupConfig:
    return BuiltupConfig.model_validate(yaml.safe_load(Path(path).read_text()))
