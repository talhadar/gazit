"""Reproducible chip plan for the MENA training set.

Candidate locations are drawn per sub-region, clipped to land, scored by the class
fractions of the 4-class WorldCover labels around them, and sampled with probability
proportional to a weight that favours Agricultural / Built-up / Water chips. Pure
desert (chips that are all Other) keeps only a small floor weight.

Everything random comes from the config seed. The class-fraction lookup is injected, so
the plan is deterministic given the label source and testable offline.
"""

import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from landcover.classes import CLASS_NAMES
from landcover.config import SamplerConfig, SubregionSpec
from landcover.regions import country_bbox, country_of, in_country, near_country

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
HELDOUT = "heldout"

# Fractions of Other, Agricultural, Built-up, Water (class code order), or None off land.
FractionsFn = Callable[[float, float], Sequence[float] | None]


@dataclass(frozen=True)
class PlannedChip:
    id: str
    lon: float
    lat: float
    subregion: str
    country: str
    block_id: str
    split: str  # train / val / test, or "heldout" for the held-out country
    fractions: tuple[float, float, float, float]


@dataclass
class ChipPlan:
    seed: int
    chips: list[PlannedChip]
    summary: dict


def block_id(lon: float, lat: float, size_deg: float = 2.0) -> str:
    return f"{math.floor(lon / size_deg)}_{math.floor(lat / size_deg)}"


def assign_splits(
    extent: tuple[float, float, float, float],
    block_deg: float,
    fractions: tuple[float, float, float],
    seed: int,
) -> dict[str, str]:
    """Split every geographic block of the extent into train/val/test in the given ratio.

    The assignment covers the whole extent grid, not just blocks that hold chips, so it
    doesn't change with the chip plan, and all chips of a block share a split.
    """
    lon_min, lat_min, lon_max, lat_max = extent
    ixs = range(math.floor(lon_min / block_deg), math.ceil(lon_max / block_deg))
    iys = range(math.floor(lat_min / block_deg), math.ceil(lat_max / block_deg))
    blocks = [f"{ix}_{iy}" for ix in ixs for iy in iys]
    order = np.random.default_rng([seed, 1]).permutation(len(blocks))
    n_train = round(fractions[0] * len(blocks))
    n_val = round(fractions[1] * len(blocks))
    split_of = {}
    for rank, i in enumerate(order):
        split_of[blocks[i]] = (
            "train" if rank < n_train else "val" if rank < n_train + n_val else "test"
        )
    return split_of


def _subregion_of(lon: float, lat: float, subregions: Sequence[SubregionSpec]) -> str | None:
    for spec in subregions:
        x0, y0, x1, y1 = spec.box
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            return spec.name
    return None


def _weights(fractions: np.ndarray, cfg: SamplerConfig) -> np.ndarray:
    """Sampling weight per candidate; `fractions` is (n, 4) in class code order."""
    return (
        cfg.weight_floor
        + cfg.weight_agricultural * fractions[:, 1]
        + cfg.weight_built_up * fractions[:, 2]
        + cfg.weight_water * fractions[:, 3]
    )


def _candidates(cfg, rng, box, count, accept):
    """Uniform random points in `box` (clipped to the extent) that pass `accept`, which
    returns a (subregion, country) pair or None."""
    x0, y0, x1, y1 = box
    ex0, ey0, ex1, ey1 = cfg.extent
    x0, y0, x1, y1 = max(x0, ex0), max(y0, ey0), min(x1, ex1), min(y1, ey1)
    lons = rng.uniform(x0, x1, count)
    lats = rng.uniform(y0, y1, count)
    out = []
    for lon, lat in zip(lons.tolist(), lats.tolist(), strict=True):
        hit = accept(lon, lat)
        if hit is not None:
            out.append((lon, lat, *hit))
    return out


def _draw_stratum(
    cfg: SamplerConfig,
    rng: np.random.Generator,
    box,
    accept,
    n_chips: int,
    fractions_fn: FractionsFn,
    workers: int,
):
    """Eligible land candidates with their class fractions, for one stratum."""
    target = cfg.candidate_oversample * n_chips
    pool: list[tuple] = []
    for _ in range(6):  # extra rounds when most of the box is sea or outside the outlines
        cands = _candidates(cfg, rng, box, max(target - len(pool), 1) * 2, accept)
        if workers > 1:
            with ThreadPoolExecutor(workers) as ex:
                fracs = list(ex.map(lambda c: fractions_fn(c[0], c[1]), cands))
        else:
            fracs = [fractions_fn(c[0], c[1]) for c in cands]
        pool += [(*c, tuple(f)) for c, f in zip(cands, fracs, strict=True) if f is not None]
        if len(pool) >= target:
            break
    return pool


def _select(cfg: SamplerConfig, rng: np.random.Generator, pool, n_chips: int):
    """Weighted sampling without replacement (Efraimidis-Spirakis) that also keeps chips
    at least `min_separation_deg` apart."""
    if not pool:
        return []
    fractions = np.array([p[4] for p in pool])
    weights = _weights(fractions, cfg)
    keys = np.log(rng.uniform(size=len(pool))) / weights  # larger = picked earlier
    chosen: list[int] = []
    xy = np.array([(p[0], p[1]) for p in pool])
    for i in np.argsort(-keys):
        if len(chosen) == n_chips:
            break
        if chosen and (np.abs(xy[chosen] - xy[i]).max(axis=1) < cfg.min_separation_deg).any():
            continue
        chosen.append(int(i))
    return [pool[i] for i in chosen]


def build_plan(
    cfg: SamplerConfig, seed: int, fractions_fn: FractionsFn, workers: int = 1
) -> ChipPlan:
    """Draw the chip plan: configured chips per sub-region plus the held-out country's own."""
    split_of = assign_splits(cfg.extent, cfg.block_deg, cfg.split_fractions, seed)
    held = cfg.heldout_country

    def regular(name):
        return lambda lon, lat: _regular(name, lon, lat)

    def _regular(name, lon, lat):
        sub = _subregion_of(lon, lat, cfg.subregions)
        country = country_of(lon, lat)
        # Boxes overlap; a stratum only keeps the points that the priority order gives it.
        if sub != name or country is None or country == held:
            return None
        if near_country(lon, lat, held, cfg.heldout_buffer_deg):
            return None  # keep a gap so held-out neighbours can't leak into training
        return sub, country

    def heldout(lon, lat):
        sub = _subregion_of(lon, lat, cfg.subregions)
        if sub is None or not in_country(lon, lat, held):
            return None
        return sub, held

    strata = [
        (spec.name, spec.name, spec.box, regular(spec.name), spec.chips) for spec in cfg.subregions
    ]
    if cfg.heldout_chips:
        strata.append((held.lower(), HELDOUT, country_bbox(held), heldout, cfg.heldout_chips))

    chips: list[PlannedChip] = []
    pooled = []
    per_stratum = {}
    for k, (prefix, name, box, accept, n_chips) in enumerate(strata):
        rng = np.random.default_rng([seed, 2, k])
        pool = _draw_stratum(cfg, rng, box, accept, n_chips, fractions_fn, workers)
        picked = _select(cfg, rng, pool, n_chips)
        if len(picked) < n_chips:
            log.warning("Stratum %s: planned %d of %d chips", name, len(picked), n_chips)
        pooled += pool
        per_stratum[name] = {"target": n_chips, "planned": len(picked)}
        for i, (lon, lat, sub, country, frac) in enumerate(picked):
            bid = block_id(lon, lat, cfg.block_deg)
            chips.append(
                PlannedChip(
                    id=f"{prefix}_{i:04d}",
                    lon=round(lon, 5),
                    lat=round(lat, 5),
                    subregion=sub,
                    country=country,
                    block_id=bid,
                    split=HELDOUT if country == held else split_of[bid],
                    fractions=tuple(round(f, 4) for f in frac),
                )
            )
    return ChipPlan(seed=seed, chips=chips, summary=_summarize(chips, pooled, per_stratum))


def _mean_fractions(rows) -> dict[str, float]:
    mean = np.mean(np.array(list(rows)), axis=0) if rows else np.zeros(len(CLASS_NAMES))
    return {name: round(float(m), 4) for name, m in zip(CLASS_NAMES.values(), mean, strict=True)}


def _summarize(chips, pool, per_stratum) -> dict:
    return {
        "chips": len(chips),
        "strata": per_stratum,
        "per_subregion": dict(Counter(c.subregion for c in chips)),
        "per_split": dict(Counter(c.split for c in chips)),
        "per_country": dict(Counter(c.country for c in chips)),
        # Mean class fractions of the plan vs. of all eligible candidates, which is what
        # uniform sampling over the same strata would give.
        "class_fractions": {
            "planned": _mean_fractions([c.fractions for c in chips]),
            "uniform": _mean_fractions([p[4] for p in pool]),
        },
    }


def write_plan(plan: ChipPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": plan.seed,
        "summary": plan.summary,
        "chips": [asdict(c) for c in plan.chips],
    }
    path.write_text(json.dumps(payload, indent=1))


def read_plan(path: Path) -> ChipPlan:
    raw = json.loads(path.read_text())
    chips = [PlannedChip(**{**c, "fractions": tuple(c["fractions"])}) for c in raw["chips"]]
    return ChipPlan(seed=raw["seed"], chips=chips, summary=raw["summary"])
