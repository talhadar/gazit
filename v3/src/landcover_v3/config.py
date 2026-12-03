"""v3 config. Label-shaping sections feed ``label_fingerprint``: any change rebuilds the labels."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

TILE_RE = re.compile(r"^\d{2}[C-HJ-NP-X][A-HJ-NP-Z]{2}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def validate_tile(tile: str) -> str:
    if not TILE_RE.match(tile):
        raise ValueError(f"invalid MGRS tile code: {tile!r}")
    return tile


class Tiles(_Strict):
    train: list[str]
    holdout: list[str]

    @field_validator("train", "holdout")
    @classmethod
    def _tiles(cls, v: list[str]) -> list[str]:
        return [validate_tile(t) for t in v]

    @model_validator(mode="after")
    def _disjoint(self) -> "Tiles":
        both = set(self.train) & set(self.holdout)
        if both:
            raise ValueError(f"tiles in both train and holdout: {sorted(both)}")
        return self


class Classes(_Strict):
    codes: dict[str, int]
    nodata: int = 255

    @model_validator(mode="after")
    def _check(self) -> "Classes":
        want = {"water", "agricultural", "building", "other_human_made", "other"}
        if set(self.codes) != want:
            raise ValueError(f"classes.codes must name exactly {sorted(want)}")
        vals = [*self.codes.values(), self.nodata]
        if len(set(vals)) != len(vals) or not all(0 <= v <= 255 for v in vals):
            raise ValueError("class codes and nodata must be distinct values in 0..255")
        return self


class BuildingTags(_Strict):
    require: list[str] = ["building=*"]
    exclude_values: list[str] = ["no", "ruins", "construction"]

    def ohsome_filter(self) -> str:
        """ohsome filter: polygons carrying the required tags, minus the excluded building values."""
        parts = [*self.require, "geometry:polygon"]
        if self.exclude_values:
            parts.append(f"not building in ({', '.join(self.exclude_values)})")
        return " and ".join(parts)


class Osm(_Strict):
    snapshot: str
    api_url: str = "https://api.ohsome.org/v1/elements/geometry"
    timeout_s: float = 300
    retries: int = 3
    split: int = 1
    max_depth: int = 3
    max_features_per_box: int = 200_000
    building: BuildingTags = BuildingTags()

    @field_validator("snapshot")
    @classmethod
    def _date(cls, v: str) -> str:
        if not DATE_RE.match(v):
            raise ValueError("osm.snapshot must be YYYY-MM-DD")
        return v

    @model_validator(mode="after")
    def _pos(self) -> "Osm":
        if self.split < 1 or self.max_depth < 0 or self.retries < 1 or self.max_features_per_box < 1:
            raise ValueError("osm.split/retries/max_features_per_box must be >= 1 and max_depth >= 0")
        return self


class LabelRules(_Strict):
    building_min_fraction: float = 0.5
    supersample: int = 4

    @model_validator(mode="after")
    def _check(self) -> "LabelRules":
        if not 0 < self.building_min_fraction <= 1:
            raise ValueError("building_min_fraction must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        return self


class Config(_Strict):
    year: int
    tiles: Tiles
    classes: Classes
    osm: Osm
    labels: LabelRules = LabelRules()

    def label_fingerprint(self) -> str:
        """Hash of everything that shapes the label rasters: class codes, OSM snapshot and tags, thresholds.
        The API URL, timeouts, retries and box splitting only change how data is fetched, not what it is."""
        osm = self.osm.model_dump(mode="json", exclude={"api_url", "timeout_s", "retries", "split",
                                                         "max_depth", "max_features_per_box"})
        payload = {"classes": self.classes.model_dump(mode="json"), "osm": osm,
                   "labels": self.labels.model_dump(mode="json")}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
