"""v3 config: the tile sets, the training window and the compositing rules (validated YAML)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .grid import known_tiles

TILE_RE = re.compile(r"^\d{2}[C-HJ-NP-X][A-HJ-NP-Z]{2}$")
MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


def validate_tile(tile: str) -> str:
    if not TILE_RE.match(tile):
        raise ValueError(f"invalid MGRS tile code: {tile!r}")
    if tile not in known_tiles():
        raise ValueError(f"tile {tile!r} is not in the tile grid")
    return tile


def parse_month(s: str) -> tuple[int, int]:
    """'2026-01' -> (2026, 1)."""
    m = MONTH_RE.match(s)
    if not m:
        raise ValueError(f"invalid month {s!r}: expected YYYY-MM")
    return int(m[1]), int(m[2])


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tiles(_Strict):
    train: list[str]
    holdout: list[str]
    gaza: list[str] = []   # visual-check tile: built like the others, never trained on or scored

    @field_validator("train", "holdout", "gaza")
    @classmethod
    def _tiles(cls, v: list[str]) -> list[str]:
        return [validate_tile(t) for t in v]

    @model_validator(mode="after")
    def _disjoint(self) -> "Tiles":
        groups = {"train": self.train, "holdout": self.holdout, "gaza": self.gaza}
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = set(groups[a]) & set(groups[b])
                if overlap:
                    raise ValueError(f"tiles in both {a} and {b}: {sorted(overlap)}")
        return self

    @property
    def all(self) -> list[str]:
        return [*self.train, *self.holdout, *self.gaza]


class Window(_Strict):
    """Inclusive month range of the imagery, e.g. 2025-12 .. 2026-11."""
    start: str
    end: str

    @model_validator(mode="after")
    def _check(self) -> "Window":
        if parse_month(self.start) > parse_month(self.end):
            raise ValueError("window start is after end")
        return self

    def months(self) -> list[tuple[int, int]]:
        (y, m), end = parse_month(self.start), parse_month(self.end)
        out = []
        while (y, m) <= end:
            out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out

    def years(self) -> list[int]:
        return sorted({y for y, _ in self.months()})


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


class Osm(_Strict):
    """The pinned Geofabrik extracts: ``<base_url>/<region>/<name>-<yymmdd>.osm.pbf`` for each region."""
    date: str = "2026-12-01"
    base_url: str = "https://download.geofabrik.de"
    regions: list[str] = []          # e.g. "asia/jordan"; the extract name is the last path segment

    @field_validator("date")
    @classmethod
    def _date(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            raise ValueError(f"invalid OSM date {v!r}: expected YYYY-MM-DD")
        return v

    @field_validator("regions")
    @classmethod
    def _regions(cls, v: list[str]) -> list[str]:
        for r in v:
            if not re.fullmatch(r"[a-z0-9-]+(/[a-z0-9-]+)+", r):
                raise ValueError(f"invalid Geofabrik region {r!r}: expected e.g. 'asia/jordan'")
        if len(set(v)) != len(v):
            raise ValueError("duplicate OSM regions")
        return v


class BuildingRule(_Strict):
    exclude_values: list[str] = ["no", "ruins", "construction"]   # building=<these> is not a building
    min_coverage: float = 0.5        # footprint coverage of a pixel at or above which it is "building"
    supersample: int = 4             # coverage is measured on a supersample x supersample grid per pixel

    @model_validator(mode="after")
    def _check(self) -> "BuildingRule":
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        return self


LINE_WIDTHS_M = {          # "tag=value" -> full width in metres of the buffered centre line
    "highway=motorway": 25, "highway=motorway_link": 10, "highway=trunk": 20, "highway=trunk_link": 9,
    "highway=primary": 14, "highway=primary_link": 8, "highway=secondary": 12, "highway=secondary_link": 7,
    "highway=tertiary": 10, "highway=tertiary_link": 6, "highway=unclassified": 8, "highway=residential": 7,
    "highway=living_street": 6, "highway=road": 6, "highway=service": 5,
    "railway=rail": 6, "railway=light_rail": 6, "railway=narrow_gauge": 6, "railway=tram": 6,
    "aeroway=runway": 45, "aeroway=taxiway": 20,
}
AREA_TAGS = {              # an area carrying any of these tag values is other_human_made
    "aeroway": ["runway", "taxiway", "apron"],
    "amenity": ["parking"],
    "landuse": ["industrial", "commercial", "retail", "construction", "quarry", "landfill", "railway"],
    "power": ["plant", "substation", "generator"],
    "man_made": ["works", "wastewater_plant", "water_works", "storage_tank", "silo", "gasometer"],
}
EXCLUDE_TAGS = {           # an element carrying any of these is never other_human_made ("*" = any value)
    "landuse": ["residential", "cemetery", "military"],
    "aeroway": ["aerodrome"],
    "amenity": ["grave_yard"],
    "leisure": ["pitch"],
    "military": ["*"],
}


class OtherHumanMadeRule(_Strict):
    line_widths_m: dict[str, float] = LINE_WIDTHS_M
    area_tags: dict[str, list[str]] = AREA_TAGS
    exclude_tags: dict[str, list[str]] = EXCLUDE_TAGS
    skip_tunnels: bool = True        # ways with tunnel=* other than "no" are not visible from above
    min_coverage: float = 0.5
    supersample: int = 4

    @field_validator("line_widths_m")
    @classmethod
    def _widths(cls, v: dict[str, float]) -> dict[str, float]:
        for k, w in v.items():
            if not re.fullmatch(r"[a-z_:]+=[A-Za-z0-9_:]+", k):
                raise ValueError(f"invalid line width key {k!r}: expected tag=value")
            if w <= 0:
                raise ValueError(f"line width for {k} must be > 0")
        return v

    @model_validator(mode="after")
    def _check(self) -> "OtherHumanMadeRule":
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        return self

    def parse_key(self) -> dict:
        """The parts of the rule that decide which OSM features are extracted (not how they are rasterised)."""
        return {"line_widths_m": self.line_widths_m, "area_tags": self.area_tags,
                "exclude_tags": self.exclude_tags, "skip_tunnels": self.skip_tunnels}


AGRICULTURAL_TAGS = {      # an area carrying any of these tag values is agricultural (orchards included, by decision)
    "landuse": ["farmland", "orchard", "vineyard", "greenhouse_horticulture", "plant_nursery", "allotments"],
}


class AgriculturalRule(_Strict):
    tags: dict[str, list[str]] = AGRICULTURAL_TAGS    # unlisted values (meadow, grass, farmyard, ...) are not agricultural
    min_coverage: float = 0.5
    supersample: int = 4

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v or any(not values for values in v.values()):
            raise ValueError("agricultural tags need at least one key, each with at least one value")
        return v

    @model_validator(mode="after")
    def _check(self) -> "AgriculturalRule":
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        return self

    def parse_key(self) -> dict:
        """The parts of the rule that decide which OSM features are extracted (not how they are rasterised)."""
        return {"tags": self.tags}


OTHER_TAGS = {             # positive natural / semi-natural tags: an area carrying any of these is 'other'
    "natural": ["scrub", "heath", "grassland", "bare_rock", "sand", "scree", "wood"],
    "landuse": ["meadow", "grass", "forest"],
    "leisure": ["nature_reserve"],
    "boundary": ["protected_area", "national_park"],
}
OTHER_EXCLUDE_TAGS = {     # areas carrying these are cut out of 'other' (wetland, beach, salt flat), whatever else covers them
    "natural": ["wetland", "beach", "mud"],
    "landuse": ["salt_pond"],
    "wetland": ["*"],
    "salt": ["yes"],
}


class OtherRule(_Strict):
    """'other' only from positive tags; untagged pixels stay unlabelled. Lowest precedence, and cleared near other classes."""
    tags: dict[str, list[str]] = OTHER_TAGS
    exclude_tags: dict[str, list[str]] = OTHER_EXCLUDE_TAGS
    clearance_m: float = 20          # 'other' pixels this close to a building / other_human_made / agricultural area are unlabelled
    min_coverage: float = 0.5
    supersample: int = 4

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v or any(not values for values in v.values()):
            raise ValueError("other tags need at least one key, each with at least one value")
        return v

    @model_validator(mode="after")
    def _check(self) -> "OtherRule":
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        if self.clearance_m < 0:
            raise ValueError("clearance_m must be >= 0")
        return self

    def parse_key(self) -> dict:
        """The parts of the rule that decide which OSM features are extracted (not how they are rasterised)."""
        return {"tags": self.tags, "exclude_tags": self.exclude_tags}


WATER_TAGS = {             # an area carrying any of these tag values is OSM water (the coastline gives the sea)
    "natural": ["water", "bay"],
    "waterway": ["riverbank"],
    "landuse": ["reservoir"],
}
WATER_EXCLUDE_TAGS = {     # ... unless it also carries one of these (dry part of the year, or not natural water)
    "water": ["intermittent", "seasonal", "wastewater", "salt_pool", "basin"],
    "intermittent": ["yes"],
    "seasonal": ["yes", "spring", "summer", "autumn", "winter", "wet_season", "dry_season"],
}


class WaterRule(_Strict):
    """OSM water/sea combined with the monthly SCL water share (see ``water.apply_water_overlay``)."""
    tags: dict[str, list[str]] = WATER_TAGS
    exclude_tags: dict[str, list[str]] = WATER_EXCLUDE_TAGS
    min_coverage: float = 0.5        # water-area coverage of a pixel at or above which OSM calls it water
    supersample: int = 4
    min_valid_obs: int = 3           # fewer valid SCL observations in the month: unlabelled
    water_min_share: float = 0.5     # OSM water and SCL share >= this: water
    dry_max_share: float = 0.1       # OSM water and SCL share <= this: unlabelled (OSM says water, SCL sees none)
    scl_only_min_share: float = 0.7  # no OSM water and SCL share >= this: unlabelled (SCL sees water, OSM does not)

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v or any(not values for values in v.values()):
            raise ValueError("water tags need at least one key, each with at least one value")
        return v

    @model_validator(mode="after")
    def _check(self) -> "WaterRule":
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        if self.min_valid_obs < 1:
            raise ValueError("min_valid_obs must be >= 1")
        if not 0 <= self.dry_max_share < self.water_min_share <= 1:
            raise ValueError("need 0 <= dry_max_share < water_min_share <= 1")
        if not 0 < self.scl_only_min_share <= 1:
            raise ValueError("scl_only_min_share must be in (0, 1]")
        return self

    def parse_key(self) -> dict:
        """The parts of the rule that decide which OSM features are extracted (not how they are used)."""
        return {"tags": self.tags, "exclude_tags": self.exclude_tags}


class Labels(_Strict):
    building: BuildingRule = BuildingRule()
    other_human_made: OtherHumanMadeRule = OtherHumanMadeRule()
    agricultural: AgriculturalRule = AgriculturalRule()
    other: OtherRule = OtherRule()
    water: WaterRule = WaterRule()
    min_class_pixels: int = 1000     # a class with fewer pixels in a tile: no samples (train) / "insufficient" (holdout)

    @field_validator("min_class_pixels")
    @classmethod
    def _min_class_pixels(cls, v: int) -> int:
        if v < 0:
            raise ValueError("min_class_pixels must be >= 0")
        return v


class ReportRule(_Strict):
    """Previews of the label coverage report: the ``preview_windows`` most class-diverse windows of each tile."""
    preview_windows: int = 3
    window_px: int = 512             # side of a preview window in 10 m pixels

    @field_validator("preview_windows", "window_px")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("must be >= 1")
        return v


class Sampling(_Strict):
    """Training samples: ``per_class_per_tile`` pixels per class and training tile, spread evenly over the window's months."""
    seed: int = 42
    per_class_per_tile: int = 20000

    @field_validator("per_class_per_tile")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("per_class_per_tile must be >= 1")
        return v


class Model(_Strict):
    """LightGBM multiclass. The seed comes from ``Sampling.seed``; training is deterministic."""
    num_rounds: int = 300
    device: Literal["cpu", "gpu", "cuda"] = "cpu"   # LightGBM device_type; gpu = OpenCL build, cuda = CUDA build
    gpu_device_id: int | None = None                # gpu/cuda only: which device (None = LightGBM's default)
    params: dict[str, float | int | bool | str] = {
        "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
        "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0}
    n_trials: int = 0                # Optuna trials with tile-grouped CV; 0 = no tuning (params used as given)
    cv_folds: int = 3                # tile-grouped folds per trial (capped at the number of training tiles)
    prior_correction: bool = False   # at inference, reweight toward the training tiles' natural class frequencies
    lag_dropout: float = 0.12        # seasonal training: chance per row and lag that the lag's features are blanked
    min_valid_months: int = 6        # yearly mode: fewer valid months (of the 12) in the stack = nodata / not trained on

    @field_validator("min_valid_months")
    @classmethod
    def _min_months(cls, v: int) -> int:
        if not 1 <= v <= 12:
            raise ValueError("min_valid_months must be in [1, 12]")
        return v

    @field_validator("lag_dropout")
    @classmethod
    def _dropout(cls, v: float) -> float:
        if not 0 <= v < 1:
            raise ValueError("lag_dropout must be in [0, 1)")
        return v

    @field_validator("n_trials")
    @classmethod
    def _trials(cls, v: int) -> int:
        if v < 0:
            raise ValueError("n_trials must be >= 0")
        return v

    @field_validator("cv_folds")
    @classmethod
    def _folds(cls, v: int) -> int:
        if v < 2:
            raise ValueError("cv_folds must be >= 2")
        return v

    @field_validator("num_rounds")
    @classmethod
    def _rounds(cls, v: int) -> int:
        if v < 1:
            raise ValueError("num_rounds must be >= 1")
        return v


class Evaluation(_Strict):
    """Acceptance gates, checked on every holdout tile."""
    macro_f1: float = 0.75
    building_f1: float = 0.70
    agri_precision: float = 0.70

    @field_validator("macro_f1", "building_f1", "agri_precision")
    @classmethod
    def _unit(cls, v: float) -> float:
        if not 0 <= v <= 1:
            raise ValueError("gate thresholds must be in [0, 1]")
        return v


class Config(_Strict):
    tiles: Tiles
    window: Window
    compositing: Compositing
    osm: Osm = Osm()
    labels: Labels = Labels()
    report: ReportRule = ReportRule()
    sampling: Sampling = Sampling()
    model: Model = Model()
    evaluation: Evaluation = Evaluation()

    def tile_months(self, tiles: list[str] | None = None,
                    months: list[tuple[int, int]] | None = None) -> list[tuple[str, int, int]]:
        """Every ``(tile, year, month)`` of the window (optionally restricted), tile-major."""
        in_window = self.window.months()
        sel_tiles = tiles if tiles is not None else self.tiles.all
        sel_months = months if months is not None else in_window
        outside = [f"{y}-{m:02d}" for y, m in sel_months if (y, m) not in in_window]
        if outside:
            raise ValueError(f"months outside the window {self.window.start}..{self.window.end}: {outside}")
        unknown = [t for t in sel_tiles if t not in self.tiles.all]
        if unknown:
            raise ValueError(f"tiles not in the config: {unknown}")
        wanted = set(sel_months)
        return [(t, y, m) for t in sel_tiles for y, m in in_window if (y, m) in wanted]

    def hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        return Config.model_validate(yaml.safe_load(f))
