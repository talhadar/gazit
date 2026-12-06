"""Multi-tile, 12-month composite runs with progress logging and an attention report."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .composite_io import build_month
from .config import Config
from .paths import composite_path, composite_stats_path
from .s3fetch import Fetcher
from .search import Scene

log = logging.getLogger("landcover_v3.composite")

# A month needs attention when too much of it is fallback/nodata.
ATTENTION_BAD_PCT = 20.0


@dataclass
class RunSummary:
    built: int = 0
    skipped: int = 0
    missing: list[tuple[str, int, int]] = field(default_factory=list)   # no scenes in catalogue
    failed: list[tuple[str, int, int, str]] = field(default_factory=list)
    attention: list[dict] = field(default_factory=list)


def month_report(tile: str, year: int, month: int) -> dict | None:
    p = composite_stats_path(tile, year, month)
    if not (composite_path(tile, year, month).exists() and p.exists()):
        return None
    st = p.read_json()
    st.update(tile=tile, year=year, month=month)
    st["needs_attention"] = (st["pct_fallback"] + st["pct_nodata"]) >= ATTENTION_BAD_PCT
    return st


def run_composites(items: list[tuple[str, int, int]], scenes_for, fetcher: Fetcher, cfg: Config,
                   keep_raw: bool = False) -> RunSummary:
    """Build the given ``(tile, year, month)`` composites, tile by tile. One failing month never stops
    the run; a rerun resumes (finished tile-months are skipped)."""
    summary = RunSummary()
    by_tile: dict[str, list[tuple[int, int]]] = {}
    for tile, y, m in items:
        by_tile.setdefault(tile, []).append((y, m))
    for ti, (tile, months) in enumerate(by_tile.items(), 1):
        # nothing to build for this tile: no catalogue lookup either (a second run does no work)
        todo = any(not composite_path(tile, y, m).exists() for y, m in months)
        scenes: list[Scene] = scenes_for(tile) if todo else []
        for mi, (y, m) in enumerate(months, 1):
            log.info("[tile %d/%d %s] [month %d/%d] %d-%02d", ti, len(by_tile), tile, mi, len(months), y, m)
            existed = composite_path(tile, y, m).exists()
            try:
                out = build_month(tile, y, m, scenes, fetcher, cfg, keep_raw=keep_raw)
            except Exception as e:  # network drops etc.; rerun resumes
                log.error("%s %d-%02d failed: %s", tile, y, m, e)
                summary.failed.append((tile, y, m, str(e)))
                continue
            if out is None:
                summary.missing.append((tile, y, m))
            elif existed:
                summary.skipped += 1
            else:
                summary.built += 1
            rep = month_report(tile, y, m)
            if rep and rep["needs_attention"]:
                summary.attention.append(rep)
        log_tile_summary(tile, months)
    log_run_summary(summary)
    return summary


def log_tile_summary(tile: str, months: list[tuple[int, int]]) -> None:
    reps = [r for y, m in months if (r := month_report(tile, y, m))]
    log.info("%s: %d/%d composites present", tile, len(reps), len(months))
    for r in reps:
        flag = "  <-- ATTENTION" if r["needs_attention"] else ""
        log.info("  %s %d-%02d scenes %d/%d clean %5.1f%% fallback %5.1f%% nodata %5.1f%%%s", tile, r["year"], r["month"],
                 r["scenes_used"], r["scenes_available"], r["pct_clean"], r["pct_fallback"], r["pct_nodata"], flag)


def log_run_summary(s: RunSummary) -> None:
    log.info("run done: built %d, already present %d, no scenes %d, failed %d, need attention %d",
             s.built, s.skipped, len(s.missing), len(s.failed), len(s.attention))
    for tile, y, m in s.missing:
        log.warning("no scenes: %s %d-%02d", tile, y, m)
    for tile, y, m, err in s.failed:
        log.error("FAILED: %s %d-%02d: %s", tile, y, m, err)
