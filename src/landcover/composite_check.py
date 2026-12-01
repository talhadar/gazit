"""Check that the composites the seasonal model reads resolve through the storage layer.

Training needs, per training tile, the 4 composites of its month set (anchor + cyclic lags, all
from the label year); evaluation scores the holdout tiles on all 12 months; the Gaza window
(36RXV) is checked for two years.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config
from .paths import composite_path

MONTH_SETS: tuple[tuple[int, ...], ...] = ((1, 4, 7, 10), (2, 5, 8, 11), (3, 6, 9, 12))
GAZA_TILE = "36RXV"
GAZA_YEARS = (2021, 2022)


def assign_month_sets(tiles: list[str], seed: int) -> dict[str, tuple[int, ...]]:
    """Deterministic month-set assignment, balanced (5/4/4 for 13 tiles). Tiles are dealt round-robin
    in sorted order, so neighbouring tiles (same UTM zone / region) land in different sets."""
    shift = seed % 3
    return {t: MONTH_SETS[(i + shift) % 3] for i, t in enumerate(sorted(tiles))}


@dataclass
class CheckResult:
    groups: dict[str, list[tuple[str, int, int]]]  # group -> [(tile, year, month)]
    missing: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(self.missing.values())

    def count(self, group: str) -> int:
        return len(self.groups[group])


def required_composites(cfg: Config) -> dict[str, list[tuple[str, int, int]]]:
    y = cfg.year
    sets = assign_month_sets(cfg.tiles.train, cfg.sampling.seed)
    return {
        "phase": [(t, y, m) for t in sorted(sets) for m in sets[t]],
        "holdout": [(t, y, m) for t in sorted(cfg.tiles.holdout) for m in range(1, 13)],
        "gaza": [(GAZA_TILE, yr, m) for yr in GAZA_YEARS for m in range(1, 13)],
    }


def check_composites(cfg: Config) -> CheckResult:
    groups = required_composites(cfg)
    res = CheckResult(groups)
    for name, items in groups.items():
        res.missing[name] = [(t, y, m) for t, y, m in items if not composite_path(t, y, m).exists()]
    return res


def report(res: CheckResult) -> str:
    lines = []
    for name in res.groups:
        miss = res.missing[name]
        lines.append(f"{name}: {res.count(name) - len(miss)}/{res.count(name)} composites resolve")
        lines += [f"  missing {t} {y}-{m:02d}" for t, y, m in miss]
    return "\n".join(lines)
