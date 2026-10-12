"""Builds the sampled-pixel Parquet table by streaming chips from Planetary Computer.

The build is resumable. Every finished chip leaves a small Parquet shard plus a line in a
ledger, both under `<table>.parts/`. A rerun skips chips the ledger lists as finished, so a
crash loses at most the chip in flight and never duplicates rows. When every chip has been
handled the shards are merged into the final table (with the overall pixel cap applied) and
deleted; the tiny ledger stays so a rerun knows the build is complete.
"""

import json
import logging
import time
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pystac_client.exceptions
import requests
from rasterio.warp import transform as warp_transform

from landcover import planetary
from landcover.classes import CLASS_NAMES, NODATA, map_worldcover
from landcover.config import ChipSpec, Config
from landcover.features import FEATURE_NAMES, FEATURE_VERSION, HALO, compute_features, to_storage
from landcover.sampler import block_id, read_plan
from landcover.scenes import MIN_DATES, SceneReport, find_chip_scenes, season_of

log = logging.getLogger(__name__)

# Errors worth retrying: network and server trouble. Anything else is a bug or bad data.
TRANSIENT_ERRORS = (OSError, requests.RequestException, pystac_client.exceptions.APIError)

DONE = "done"  # chip contributed rows
EMPTY = "empty"  # no clear scene or no usable pixels: deterministic, so not retried
FAILED = "failed"  # kept failing after retries; retried on the next run


def sample_pixels(
    labels: np.ndarray, valid: np.ndarray, cap_per_class: int, rng: np.random.Generator
) -> np.ndarray:
    """Flat indices of up to `cap_per_class` random valid, labelled pixels per class."""
    usable = valid & (labels != NODATA)
    flat_labels = labels.ravel()
    picked = []
    for cls in CLASS_NAMES:
        idx = np.flatnonzero(usable.ravel() & (flat_labels == cls))
        if len(idx) > cap_per_class:
            idx = rng.choice(idx, cap_per_class, replace=False)
        picked.append(idx)
    return np.sort(np.concatenate(picked))


def balanced_quotas(counts: dict[int, int], total: int) -> dict[int, int]:
    """Rows to keep per class, at most `total` in all and as even as the data allows:
    classes with fewer rows than an even share keep them all, the rest split the surplus."""
    quotas = {}
    remaining = total
    left = sorted(counts, key=counts.get)
    while left:
        share = remaining // len(left)
        if counts[left[0]] <= share:
            quotas[left[0]] = counts[left[0]]
            remaining -= counts[left[0]]
            left.pop(0)
        else:
            quotas.update({cls: share for cls in left})
            break
    return quotas


def retry_transient(fn: Callable, attempts: int, delay: float, sleep=time.sleep):
    """Call `fn()`, retrying transient network errors with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TRANSIENT_ERRORS as exc:
            if attempt == attempts:
                raise
            wait = delay * 2 ** (attempt - 1)
            log.warning("Transient error (%s); retry %d of %d in %.0fs", exc, attempt, attempts - 1, wait)
            sleep(wait)


def limit_chips(chips: list[ChipSpec], n: int | None) -> list[ChipSpec]:
    """The first `n` chips taking turns across strata, so a small run still covers them all."""
    if n is None or n >= len(chips):
        return chips
    strata: dict[str, list[ChipSpec]] = {}
    for chip in chips:
        strata.setdefault(chip.id.rsplit("_", 1)[0], []).append(chip)
    rounds = max(len(group) for group in strata.values())
    ordered = [g[i] for i in range(rounds) for g in strata.values() if i < len(g)]
    return ordered[:n]


def resolve_chips(cfg: Config) -> list[ChipSpec]:
    """Chips to build: the config's own `[[chips]]` (tracer) or else the sampler's plan."""
    if cfg.chips:
        return limit_chips(list(cfg.chips), cfg.max_chips)
    if cfg.sampler is None:
        raise ValueError("The config has neither [[chips]] nor a [sampler] section")
    if not cfg.sampler.plan_path.exists():
        raise FileNotFoundError(f"{cfg.sampler.plan_path} not found; run `landcover plan-chips` first")
    plan = read_plan(cfg.sampler.plan_path)
    chips = [
        ChipSpec(c.id, c.lon, c.lat, c.subregion, c.country, c.block_id, c.split)
        for c in plan.chips
    ]
    return limit_chips(chips, cfg.max_chips)


class Ledger:
    """Append-only record of handled chips, one JSON object per line."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn last line from a killed run
                self.entries[entry["chip"]] = entry

    def status(self, chip_id: str) -> str | None:
        return self.entries.get(chip_id, {}).get("status")

    def finished(self, chip_id: str) -> bool:
        return self.status(chip_id) in (DONE, EMPTY)

    def record(self, entry: dict) -> None:
        self.entries[entry["chip"]] = entry
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")


@dataclass
class BuildSummary:
    chips_planned: int = 0
    chips_processed: int = 0  # contributed rows
    chips_short: int = 0  # processed, but with fewer than MIN_DATES clear dates
    chips_skipped: dict[str, list[str]] = field(default_factory=dict)  # reason -> chip ids
    rows: int = 0
    table_mb: float = 0.0
    per_class: Counter = field(default_factory=Counter)
    per_subregion: Counter = field(default_factory=Counter)
    per_season: Counter = field(default_factory=Counter)

    @property
    def chips_skipped_total(self) -> int:
        return sum(len(v) for v in self.chips_skipped.values())


def parts_dir(cfg: Config) -> Path:
    return cfg.table_path.with_suffix(".parts")


def build_dataset(cfg: Config, sleep=time.sleep) -> BuildSummary:
    """Stream every planned chip into shards, merge them into the table, summarise."""
    chips = resolve_chips(cfg)
    parts = parts_dir(cfg)
    parts.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(parts / "ledger.jsonl")
    todo = [c for c in chips if not ledger.finished(c.id)]
    log.info("%d chips planned, %d finished earlier, %d to do", len(chips), len(chips) - len(todo), len(todo))

    catalog = planetary.open_catalog(cfg.stac_url) if todo else None
    for n, chip in enumerate(todo, 1):
        log.info("[%d/%d] chip %s", n, len(todo), chip.id)
        try:
            entry = retry_transient(
                lambda: _process_chip(cfg, catalog, chip, parts), cfg.retries, cfg.retry_delay, sleep
            )
        except Exception as exc:
            log.exception("Chip %s failed, skipping", chip.id)
            entry = {"chip": chip.id, "status": FAILED, "error": f"{type(exc).__name__}: {exc}"}
        ledger.record(entry)
    return _finalize(cfg, chips, ledger, parts)


def _finalize(cfg: Config, chips: list[ChipSpec], ledger: Ledger, parts: Path) -> BuildSummary:
    summary = BuildSummary(chips_planned=len(chips))
    shards = []
    for chip in chips:
        status = ledger.status(chip.id) or FAILED
        if status == DONE:
            summary.chips_processed += 1
            summary.chips_short += ledger.entries[chip.id]["dates"] < MIN_DATES
            shards.append(parts / f"{chip.id}.parquet")
        else:
            summary.chips_skipped.setdefault(status, []).append(chip.id)
    if summary.chips_skipped.get(FAILED):
        log.warning(
            "%d chips failed and were skipped (rerun to retry them): %s",
            len(summary.chips_skipped[FAILED]),
            ", ".join(summary.chips_skipped[FAILED]),
        )

    present = [s.exists() for s in shards]
    if shards and all(present):
        _merge_shards(cfg, shards)
        for shard in shards:
            shard.unlink()
    elif any(present) or not cfg.table_path.exists():
        # Shards of an earlier, already merged build are gone, so the table can't be extended.
        raise RuntimeError(
            f"Cannot assemble {cfg.table_path}: shards are missing. Delete {parts} to rebuild."
        )
    # else: an earlier run already merged everything and nothing new was added.

    table = pq.read_table(cfg.table_path, columns=["label", "subregion", "season"])
    summary.rows = table.num_rows
    summary.table_mb = cfg.table_path.stat().st_size / 1e6
    summary.per_class = Counter(table.column("label").to_pylist())
    summary.per_subregion = Counter(table.column("subregion").to_pylist())
    summary.per_season = Counter(table.column("season").to_pylist())
    return summary


def _merge_shards(cfg: Config, shards: list[Path]) -> None:
    """Concatenate shards into the final table, applying the overall pixel cap."""
    labels = np.concatenate([pq.read_table(s, columns=["label"]).column("label").to_numpy() for s in shards])
    keep = np.ones(len(labels), dtype=bool)
    if cfg.max_pixels is not None and len(labels) > cfg.max_pixels:
        classes, counts = np.unique(labels, return_counts=True)
        quotas = balanced_quotas(dict(zip(classes.tolist(), counts.tolist())), cfg.max_pixels)
        log.info("Capping %d rows to %d: %s", len(labels), cfg.max_pixels, quotas)
        rng = np.random.default_rng([cfg.seed, 3])
        keep[:] = False
        for cls, quota in quotas.items():
            idx = np.flatnonzero(labels == cls)
            keep[idx if quota >= len(idx) else rng.choice(idx, quota, replace=False)] = True

    schema = pq.read_schema(shards[0]).with_metadata(
        {"feature_version": FEATURE_VERSION, "feature_names": ",".join(FEATURE_NAMES)}
    )
    cfg.table_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.table_path.with_suffix(".tmp")
    offset = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for shard in shards:
            table = pq.read_table(shard)
            selected = keep[offset : offset + table.num_rows]
            offset += table.num_rows
            if selected.any():
                writer.write_table(table.filter(pa.array(selected)).cast(schema))
    tmp.replace(cfg.table_path)


def _process_chip(cfg: Config, catalog, chip: ChipSpec, parts: Path) -> dict:
    """Stream one chip's scenes into a shard; returns the ledger entry."""
    rng = np.random.default_rng([cfg.seed, 4, zlib.crc32(chip.id.encode())])
    chosen = find_chip_scenes(catalog, cfg, chip.lon, chip.lat, halo=HALO)
    SceneReport().add(chip.id, chosen)  # logs chips with too few clear dates
    chip_block = chip.block_id or block_id(chip.lon, chip.lat)
    tables = []
    seasons = []
    labels_by_grid = {}
    for choice in chosen.choices:
        item, date = choice.item, choice.date
        s2 = planetary.read_s2_chip(
            item, chip.lon, chip.lat, cfg.chip_size, cfg.invalid_scl, halo=HALO
        )
        if s2 is None:
            continue
        valid = s2.crop(s2.scene.valid)
        if valid.mean() < cfg.min_valid_fraction:
            continue

        grid = (s2.crs.to_string(), tuple(s2.transform))
        if grid not in labels_by_grid:
            worldcover = planetary.read_worldcover(catalog, s2.crs, s2.transform, cfg.chip_size)
            labels_by_grid[grid] = map_worldcover(worldcover)
        labels = labels_by_grid[grid]

        # Features see the halo, as they do in blocked prediction; only the chip is sampled.
        features = to_storage(s2.crop(compute_features(s2.scene)))
        idx = sample_pixels(labels, valid, cfg.pixels_per_class_per_chip, rng)
        if len(idx) == 0:
            continue
        rows, cols = np.unravel_index(idx, labels.shape)
        xs, ys = s2.transform * (cols + 0.5, rows + 0.5)
        lons, lats = warp_transform(s2.crs, "EPSG:4326", xs, ys)

        columns = {name: features[i].ravel()[idx] for i, name in enumerate(FEATURE_NAMES)}
        columns["label"] = labels.ravel()[idx]
        n = len(idx)
        season = season_of(date.month)
        columns.update(
            chip_id=[chip.id] * n,
            scene_id=[item.id] * n,
            date=[date] * n,
            season=[season] * n,
            lon=np.asarray(lons, dtype=np.float64),
            lat=np.asarray(lats, dtype=np.float64),
            subregion=[chip.subregion] * n,
            country=[chip.country] * n,
            block_id=[chip_block] * n,
            split=[chip.split] * n,
        )
        tables.append(pa.table(columns))
        seasons.append(season)
        log.info(
            "Chip %s: %s (%s), %d pixels, valid %.0f%%",
            chip.id, item.id, date, n, 100 * valid.mean(),
        )

    if not tables:
        return {"chip": chip.id, "status": EMPTY, "dates": 0}
    shard = parts / f"{chip.id}.parquet"
    tmp = shard.with_suffix(".tmp")
    pq.write_table(pa.concat_tables(tables), tmp, compression="zstd")
    tmp.replace(shard)  # a shard exists only if complete; the ledger line follows it
    return {
        "chip": chip.id,
        "status": DONE,
        "dates": len(tables),
        "seasons": seasons,
        "rows": sum(t.num_rows for t in tables),
    }
