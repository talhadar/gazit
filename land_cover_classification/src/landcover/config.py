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
    train_params: dict = field(default_factory=dict)
    num_boost_round: int = 200
    chips: tuple[ChipSpec, ...] = ()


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
        train_params=dict(train.get("params", {})),
        num_boost_round=train.get("num_boost_round", 200),
        chips=tuple(ChipSpec(**c) for c in raw.get("chips", [])),
    )
