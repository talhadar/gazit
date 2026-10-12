"""Loads the single TOML config file that drives every command."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ChipSpec:
    id: str
    lon: float
    lat: float
    subregion: str
    country: str
    block_id: str = ""  # computed from the location when empty
    split: str = "train"


@dataclass(frozen=True)
class SubregionSpec:
    name: str
    box: tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max
    chips: int


@dataclass(frozen=True)
class SamplerConfig:
    extent: tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max
    plan_path: Path
    # Listed in priority order: a point belongs to the first box that contains it.
    subregions: tuple[SubregionSpec, ...]
    heldout_country: str
    heldout_chips: int  # extra chips drawn only inside the held-out country
    heldout_buffer_deg: float  # no other chips this close to the held-out country
    block_deg: float
    split_fractions: tuple[float, float, float]  # train, val, test
    candidate_oversample: int  # candidates drawn per planned chip
    min_separation_deg: float
    min_land_fraction: float
    weight_floor: float  # sampling weight of a chip with only Other (e.g. desert)
    weight_agricultural: float
    weight_built_up: float
    weight_water: float


@dataclass(frozen=True)
class Config:
    seed: int
    table_path: Path
    model_path: Path
    band_layout: tuple[str, ...]
    invalid_scl: tuple[int, ...]
    stac_url: str
    year: int
    max_scene_cloud: float
    dates_per_chip: int
    chip_size: int
    min_valid_fraction: float
    pixels_per_class_per_chip: int
    max_chips: int | None = None  # build only this many chips (round-robin over strata)
    max_pixels: int | None = None  # overall cap on table rows, balanced across classes
    retries: int = 3  # attempts per chip for transient network errors
    retry_delay: float = 2.0  # seconds before the first retry; doubles each time
    train_params: dict = field(default_factory=dict)
    num_boost_round: int = 200
    chips: tuple[ChipSpec, ...] = ()
    sampler: SamplerConfig | None = None


def _load_sampler(raw: dict) -> SamplerConfig:
    return SamplerConfig(
        extent=tuple(raw["extent"]),
        plan_path=Path(raw["plan"]),
        subregions=tuple(
            SubregionSpec(s["name"], tuple(s["box"]), s["chips"]) for s in raw["subregions"]
        ),
        heldout_country=raw["heldout_country"],
        heldout_chips=raw["heldout_chips"],
        heldout_buffer_deg=raw["heldout_buffer_deg"],
        block_deg=raw["block_deg"],
        split_fractions=tuple(raw["split_fractions"]),
        candidate_oversample=raw["candidate_oversample"],
        min_separation_deg=raw["min_separation_deg"],
        min_land_fraction=raw["min_land_fraction"],
        weight_floor=raw["weight_floor"],
        weight_agricultural=raw["weight_agricultural"],
        weight_built_up=raw["weight_built_up"],
        weight_water=raw["weight_water"],
    )


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)

    # Relative paths in the config resolve against the current working directory,
    # so commands are meant to be run from the project root.
    paths = raw["paths"]
    sources = raw["sources"]
    train = raw.get("train", {})
    return Config(
        seed=raw["seed"],
        table_path=Path(paths["table"]),
        model_path=Path(paths["model"]),
        band_layout=tuple(raw["input"]["bands"]),
        invalid_scl=tuple(raw["masking"]["invalid_scl"]),
        stac_url=sources["stac_url"],
        year=sources["year"],
        max_scene_cloud=sources["max_scene_cloud"],
        dates_per_chip=sources["dates_per_chip"],
        chip_size=sources["chip_size"],
        min_valid_fraction=sources["min_valid_fraction"],
        pixels_per_class_per_chip=raw["sampling"]["pixels_per_class_per_chip"],
        max_chips=raw["sampling"].get("max_chips"),
        max_pixels=raw["sampling"].get("max_pixels"),
        retries=sources.get("retries", 3),
        retry_delay=sources.get("retry_delay", 2.0),
        train_params=dict(train.get("params", {})),
        num_boost_round=train.get("num_boost_round", 200),
        chips=tuple(ChipSpec(**c) for c in raw.get("chips", [])),
        sampler=_load_sampler(raw["sampler"]) if "sampler" in raw else None,
    )
