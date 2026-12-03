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


def _values_expr(key: str, values: list[str]) -> str:
    if not values or values == ["*"]:
        return f"{key}=*"
    return f"{key}={values[0]}" if len(values) == 1 else f"{key} in ({', '.join(values)})"


def _any_of(tags: dict[str, list[str]]) -> str:
    return "(" + " or ".join(_values_expr(k, v) for k, v in tags.items()) + ")"


DEFAULT_ROAD_WIDTHS = {"motorway": 20, "motorway_link": 10, "trunk": 16, "trunk_link": 8, "primary": 12,
                       "primary_link": 7, "secondary": 10, "secondary_link": 6, "tertiary": 8, "tertiary_link": 5,
                       "unclassified": 6, "residential": 6, "living_street": 5, "service": 4}


class OtherHumanMadeTags(_Strict):
    """Non-building built surfaces. Roads/rail are lines buffered to a width (m); ``areas`` are polygons.
    Paths, tracks and footways are absent from ``road_widths`` and so ignored; ``area_exclude`` always wins."""
    road_widths: dict[str, float] = DEFAULT_ROAD_WIDTHS
    rail_tags: dict[str, list[str]] = {"railway": ["rail", "light_rail", "narrow_gauge"]}
    rail_width: float = 6
    areas: dict[str, list[str]] = {
        "landuse": ["industrial", "commercial", "retail", "construction", "quarry", "landfill", "railway"],
        "aeroway": ["runway", "taxiway", "apron"], "amenity": ["parking"], "power": ["plant", "substation"],
        "plant:source": ["solar"], "generator:source": ["solar"], "man_made": ["works"]}
    area_exclude: dict[str, list[str]] = {
        "landuse": ["residential", "military", "cemetery"], "aeroway": ["aerodrome"],
        "military": ["*"], "leisure": ["pitch"]}

    @model_validator(mode="after")
    def _check(self) -> "OtherHumanMadeTags":
        if any(w <= 0 for w in self.road_widths.values()) or self.rail_width <= 0:
            raise ValueError("road and rail widths must be > 0")
        return self

    def roads_filter(self) -> str:
        return f"highway in ({', '.join(self.road_widths)}) and geometry:line"

    def rail_filter(self) -> str:
        return f"{_any_of(self.rail_tags)} and geometry:line"

    def areas_filter(self) -> str:
        f = f"{_any_of(self.areas)} and geometry:polygon"
        return f"{f} and not {_any_of(self.area_exclude)}" if self.area_exclude else f


class WaterTags(_Strict):
    """Inland water polygons. Sea is not tagged: it is the area outside the project's OSM land polygons."""
    tags: dict[str, list[str]] = {"natural": ["water"], "water": ["*"], "waterway": ["riverbank"],
                                  "landuse": ["reservoir", "basin"]}

    def ohsome_filter(self) -> str:
        return f"{_any_of(self.tags)} and geometry:polygon"


class AgriculturalTags(_Strict):
    """Cultivated land: ``landuse`` polygons with one of these values. Meadow, grass and farmyard are deliberately absent
    (they are not cropland); orchards and vineyards are in, as agricultural land."""
    landuse: list[str] = ["farmland", "orchard", "vineyard", "greenhouse_horticulture", "plant_nursery", "allotments"]

    @model_validator(mode="after")
    def _check(self) -> "AgriculturalTags":
        if not self.landuse or "*" in self.landuse:
            raise ValueError("osm.agricultural.landuse must list explicit values")
        return self

    def ohsome_filter(self) -> str:
        return f"{_values_expr('landuse', self.landuse)} and geometry:polygon"


class Osm(_Strict):
    snapshot: str
    api_url: str = "https://api.ohsome.org/v1/elements/geometry"
    timeout_s: float = 300
    retries: int = 3
    split: int = 1
    max_depth: int = 3
    max_features_per_box: int = 200_000
    building: BuildingTags = BuildingTags()
    other_human_made: OtherHumanMadeTags = OtherHumanMadeTags()
    water: WaterTags = WaterTags()
    agricultural: AgriculturalTags = AgriculturalTags()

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


class OtherCheck(_Strict):
    """Codes of the 2021 maps that say cropland or built-up. Such pixels are removed from ``other``; the maps never
    create a positive label. WorldCover v200: 40 cropland, 50 built-up. Esri 9-class: 5 crops, 7 built area."""
    worldcover: list[int] = [40, 50]
    esri: list[int] = [5, 7]


class LabelRules(_Strict):
    building_min_fraction: float = 0.5
    other_human_made_min_fraction: float = 0.5
    agricultural_min_fraction: float = 0.5   # farmland share (not under building / other_human_made) -> agricultural
    supersample: int = 4
    water_min_fraction: float = 0.5      # OSM water (inland or sea) share of a pixel for OSM to say "water"
    scl_water_min: float = 0.5           # monthly SCL water share >= this confirms OSM water
    scl_not_water_max: float = 0.1       # SCL water share <= this is needed to call a pixel not-water
    other_check: OtherCheck = OtherCheck()
    min_class_pixels: int = 1000         # coverage report: a class with fewer labelled pixels (monthly mean) on a tile is skipped there

    @model_validator(mode="after")
    def _check(self) -> "LabelRules":
        if not 0 < self.water_min_fraction <= 1:
            raise ValueError("water_min_fraction must be in (0, 1]")
        if not 0 <= self.scl_not_water_max < self.scl_water_min <= 1:
            raise ValueError("need 0 <= scl_not_water_max < scl_water_min <= 1")
        if not 0 < self.building_min_fraction <= 1:
            raise ValueError("building_min_fraction must be in (0, 1]")
        if not 0 < self.other_human_made_min_fraction <= 1:
            raise ValueError("other_human_made_min_fraction must be in (0, 1]")
        if not 0 < self.agricultural_min_fraction <= 1:
            raise ValueError("agricultural_min_fraction must be in (0, 1]")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")
        if self.min_class_pixels < 0:
            raise ValueError("min_class_pixels must be >= 0")
        return self


class Compositing(_Strict):
    """SCL settings that decide which observations are invalid. Defaults equal the shared compositing defaults
    (``landcover.composite_core.CompositeParams``) and must be kept in step with the config the composites were built with."""
    scl_bad: list[int] = [0, 1, 3, 8, 9, 10]
    dilate_classes: list[int] = [3, 8, 9]
    dilation_px_20m: int = 2


class ExtraMonths(_Strict):
    tile: str
    months: list[str]  # "YYYY-MM": the months to compute; their lag months are added automatically

    @field_validator("tile")
    @classmethod
    def _tile(cls, v: str) -> str:
        return validate_tile(v)

    @field_validator("months")
    @classmethod
    def _months(cls, v: list[str]) -> list[str]:
        for m in v:
            if not re.match(r"^\d{4}-(0[1-9]|1[0-2])$", m):
                raise ValueError(f"month must be YYYY-MM: {m!r}")
        return v


class Water(_Strict):
    """SCL water share sidecars: the share of valid observations SCL classes as ``water_class``."""
    water_class: int = 6
    lags: list[int] = [3, 6, 9, 12]       # seasonal (3/6/9) and yearly (12) lag months added in the backfill
    extra: list[ExtraMonths] = []         # tile-months beyond the training/holdout year (e.g. Gaza 2022)


class Report(_Strict):
    """Coverage report settings (previews only; no effect on the labels)."""
    previews_per_tile: int = 3
    preview_size: int = 768
    preview_month: int = 6

    @model_validator(mode="after")
    def _check(self) -> "Report":
        if self.previews_per_tile < 0 or self.preview_size < 16 or not 1 <= self.preview_month <= 12:
            raise ValueError("report: previews_per_tile >= 0, preview_size >= 16, preview_month 1..12")
        return self


class Config(_Strict):
    year: int
    tiles: Tiles
    classes: Classes
    osm: Osm
    labels: LabelRules = LabelRules()
    compositing: Compositing = Compositing()
    water: Water = Water()
    report: Report = Report()

    def label_fingerprint(self) -> str:
        """Hash of everything that shapes the label rasters (incl. the SCL water thresholds): class codes, OSM snapshot and tags, thresholds.
        The API URL, timeouts, retries and box splitting only change how data is fetched, not what it is;
        ``min_class_pixels`` only flags classes in the report."""
        osm = self.osm.model_dump(mode="json", exclude={"api_url", "timeout_s", "retries", "split",
                                                         "max_depth", "max_features_per_box"})
        payload = {"classes": self.classes.model_dump(mode="json"), "osm": osm,
                   "labels": self.labels.model_dump(mode="json", exclude={"min_class_pixels"})}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
