"""Seasonal scene finder: picks 2-3 clear acquisition dates per chip from different seasons.

Cloud cover is measured over the chip footprint itself, from the SCL band, rather than taken
from tile-level metadata (which is only a loose prefilter on the candidate list).
"""

import itertools
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date as Date

import pystac

from landcover import planetary
from landcover.config import Config
from landcover.imagery import SCL_BAND

log = logging.getLogger(__name__)

SEASONS = ("DJF", "MAM", "JJA", "SON")  # in calendar order, so index distance is circular
_SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                    6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

MIN_DATES = 2  # fewer clear dates than this and the chip is reported as short
MAX_CHECKS_PER_SEASON = 4  # SCL reads spent looking for a clear scene in one season


def season_of(month: int) -> str:
    return _SEASON_OF_MONTH[month]


@dataclass(frozen=True)
class SceneChoice:
    item: pystac.Item
    date: Date
    season: str
    clear_fraction: float


@dataclass
class ChipScenes:
    choices: list[SceneChoice] = field(default_factory=list)  # in calendar order

    @property
    def seasons(self) -> list[str]:
        return [c.season for c in self.choices]


def _season_gap(a: str, b: str) -> int:
    d = abs(SEASONS.index(a) - SEASONS.index(b))
    return min(d, len(SEASONS) - d)


def pick_seasons(clear: dict[str, float], k: int) -> list[str]:
    """Up to `k` seasons, as far apart in the year as possible (crops look most different
    in opposite seasons), with ties broken by clearer scenes."""
    k = min(k, len(clear))
    if k == 0:
        return []
    best = max(
        itertools.combinations(sorted(clear, key=SEASONS.index), k),
        key=lambda combo: (
            min((_season_gap(a, b) for a, b in itertools.combinations(combo, 2)), default=0),
            sum(clear[s] for s in combo),
        ),
    )
    return list(best)


def select_scenes(
    candidates: list[pystac.Item],
    clear_fraction: Callable[[pystac.Item], float | None],
    dates_per_chip: int,
    min_clear: float,
    max_checks_per_season: int = MAX_CHECKS_PER_SEASON,
) -> ChipScenes:
    """Pick scenes from `candidates` (best tile-level cloud cover first).

    Per season, the first scenes are checked with `clear_fraction` (None = chip not covered)
    until one has at least `min_clear`; then the seasons that are furthest apart win.
    Overlapping tiles and reprocessed duplicates share acquisition dates, so only one scene
    per date is considered.
    """
    by_season: dict[str, list[pystac.Item]] = {}
    seen_dates = set()
    for item in candidates:
        date = item.datetime.date()
        if date in seen_dates:
            continue
        seen_dates.add(date)
        by_season.setdefault(season_of(date.month), []).append(item)

    qualified: dict[str, SceneChoice] = {}
    for season, items in by_season.items():
        for item in items[:max_checks_per_season]:
            fraction = clear_fraction(item)
            if fraction is not None and fraction >= min_clear:
                qualified[season] = SceneChoice(item, item.datetime.date(), season, fraction)
                break

    picked = pick_seasons({s: c.clear_fraction for s, c in qualified.items()}, dates_per_chip)
    return ChipScenes([qualified[s] for s in sorted(picked, key=SEASONS.index)])


def find_chip_scenes(catalog, cfg: Config, lon: float, lat: float, halo: int = 0) -> ChipScenes:
    """Query the STAC API for `cfg.year` scenes over a chip and select its dates."""
    candidates = planetary.find_scenes(catalog, lon, lat, cfg.year, cfg.max_scene_cloud)

    def clear_fraction(item: pystac.Item) -> float | None:
        return planetary.chip_clear_fraction(
            item.assets[SCL_BAND].href, lon, lat, cfg.chip_size, cfg.invalid_scl, halo
        )

    return select_scenes(candidates, clear_fraction, cfg.dates_per_chip, cfg.min_valid_fraction)


@dataclass
class SceneReport:
    """Collects per-chip outcomes for the build summary."""

    min_dates: int = MIN_DATES
    chips: int = 0
    short: dict[str, int] = field(default_factory=dict)  # chip id -> dates found (< min_dates)
    seasons: Counter = field(default_factory=Counter)

    def add(self, chip_id: str, scenes: ChipScenes) -> None:
        self.chips += 1
        self.seasons.update(scenes.seasons)
        found = len(scenes.choices)
        if found < self.min_dates:
            self.short[chip_id] = found
            if found == 0:
                log.warning("Chip %s: no clear scene found", chip_id)
            else:
                log.warning("Chip %s: only %d clear date(s) found", chip_id, found)

    @property
    def without_scenes(self) -> int:
        return sum(1 for n in self.short.values() if n == 0)

    def summary(self) -> str:
        seasons = ", ".join(f"{s} {self.seasons[s]}" for s in SEASONS)
        return (
            f"{self.chips} chips, {len(self.short)} with fewer than {self.min_dates} clear dates "
            f"({self.without_scenes} with none); scenes per season: {seasons}"
        )
