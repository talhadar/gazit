"""Multi-tile, 12-month composite runs with progress logging and an attention report."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .composite_io import build_month
from .config import Config
from .paths import Window, composite_path, composite_stats_path
from .s3fetch import Fetcher
from .search import Scene

log = logging.getLogger("landcover.composite")

# A month needs attention when too much of it is fallback/nodata.
ATTENTION_BAD_PCT = 20.0


@dataclass
class RunSummary:
    built: int = 0
    skipped: int = 0
    missing: list[tuple[str, int]] = field(default_factory=list)   # no scenes in catalogue
    failed: list[tuple[str, int, str]] = field(default_factory=list)
    attention: list[dict] = field(default_factory=list)


def month_report(tile: str, year: int, month: int, window: Window | None = None,
                 plain_name: bool = False) -> dict | None:
    p = composite_stats_path(tile, year, month, window, plain_name)
    if not (composite_path(tile, year, month, window, plain_name).exists() and p.exists()):
        return None
    st = p.read_json()
    st.update(tile=tile, month=month)
    st["needs_attention"] = (st["pct_fallback"] + st["pct_nodata"]) >= ATTENTION_BAD_PCT
    return st


def run_composites(tiles: list[str], year: int, scenes_for, fetcher: Fetcher, cfg: Config,
                   months: list[int] | None = None, keep_raw: bool = False,
                   window: Window | None = None, plain_name: bool = False, *,
                   download_workers: int | None = None, cog_threads: int | None = None) -> RunSummary:
    """Build one tile-month at a time, continuing after failures and defaulting to four threads per phase."""
    download_workers = 4 if download_workers is None else download_workers
    cog_threads = 4 if cog_threads is None else cog_threads
    months = list(months or range(1, 13))
    summary = RunSummary()
    for ti, tile in enumerate(tiles, 1):
        scenes: list[Scene] = scenes_for(tile)
        for mi, m in enumerate(months, 1):
            log.info("[tile %d/%d %s] [month %d/%d] %d-%02d", ti, len(tiles), tile, mi, len(months), year, m)
            existed = composite_path(tile, year, m, window, plain_name).exists()
            try:
                out = build_month(tile, year, m, scenes, fetcher, cfg, keep_raw=keep_raw, window=window,
                                  plain_name=plain_name, download_workers=download_workers,
                                  cog_threads=cog_threads)
            except Exception as e:  # network drops etc.; rerun resumes
                log.error("%s %d-%02d failed: %s", tile, year, m, e)
                summary.failed.append((tile, m, str(e)))
                continue
            if out is None:
                summary.missing.append((tile, m))
            elif existed:
                summary.skipped += 1
            else:
                summary.built += 1
        for m in months:
            rep = month_report(tile, year, m, window, plain_name)
            if rep and rep["needs_attention"]:
                summary.attention.append(rep)
        log_tile_summary(tile, year, months, window, plain_name)
    log_run_summary(summary)
    return summary


def log_tile_summary(tile: str, year: int, months: list[int], window: Window | None = None,
                     plain_name: bool = False) -> None:
    reps = [r for m in months if (r := month_report(tile, year, m, window, plain_name))]
    log.info("%s: %d/%d composites present", tile, len(reps), len(months))
    for r in reps:
        flag = "  <-- ATTENTION" if r["needs_attention"] else ""
        log.info("  %s %02d scenes %d/%d clean %5.1f%% fallback %5.1f%% nodata %5.1f%%%s", tile, r["month"],
                 r["scenes_used"], r["scenes_available"], r["pct_clean"], r["pct_fallback"], r["pct_nodata"], flag)


def log_run_summary(s: RunSummary) -> None:
    log.info("run done: built %d, already present %d, no scenes %d, failed %d, need attention %d",
             s.built, s.skipped, len(s.missing), len(s.failed), len(s.attention))
    for tile, m in s.missing:
        log.warning("no scenes: %s month %02d", tile, m)
    for tile, m, err in s.failed:
        log.error("FAILED: %s month %02d: %s", tile, m, err)
