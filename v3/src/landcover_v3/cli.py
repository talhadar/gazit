"""landcover_v3 labels | water | report   (OSM + SCL label rasters per tile-month; SCL water-share sidecars; coverage report)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from landcover.logging_setup import setup_logging

from .config import load_config, validate_tile

log = logging.getLogger("landcover_v3")


def _tile(s: str) -> str:
    try:
        return validate_tile(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="landcover_v3", description=__doc__)
    p.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    sp = sub.add_parser("labels", help="Build OSM label rasters for tiles (and an optional preview PNG)")
    sp.add_argument("--config", "-c", type=Path, required=True)
    sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="default: all training and holdout tiles")
    sp.add_argument("--months", "-m", nargs="+", type=int, metavar="M", help="default: all 12 (each needs its SCL sidecar)")
    sp.add_argument("--force", action="store_true", help="rebuild even when the fingerprint matches")
    sp.add_argument("--preview", type=Path, metavar="PNG", help="write an imagery + labels picture (first tile)")
    sp.add_argument("--preview-month", type=int, default=6)
    sp.add_argument("--window", nargs=4, type=int, metavar=("COL", "ROW", "W", "H"), help="preview window")
    sp.add_argument("--verbose", "-v", action="store_true")
    rp = sub.add_parser("report", help="Label coverage report (JSON + Markdown) and preview PNGs for built label rasters")
    rp.add_argument("--config", "-c", type=Path, required=True)
    rp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="default: all training and holdout tiles")
    rp.add_argument("--months", "-m", nargs="+", type=int, metavar="M", help="default: every month that has labels")
    rp.add_argument("--no-previews", action="store_true", help="skip the preview PNGs")
    rp.add_argument("--verbose", "-v", action="store_true")
    wp = sub.add_parser("water", help="Compute SCL water-share sidecars next to the composites (backfill by default)")
    wp.add_argument("--config", "-c", type=Path, required=True)
    wp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="restrict the backfill to these tiles")
    wp.add_argument("--months", "-m", nargs="+", type=int, metavar="M", help="restrict to these months (any year)")
    wp.add_argument("--force", action="store_true", help="recompute even when the sidecar is current")
    wp.add_argument("--keep-raw", action="store_true", help="keep downloaded SCL files")
    wp.add_argument("--profile", help="CDSE credentials profile")
    wp.add_argument("--verbose", "-v", action="store_true")
    return p


def run_water(args) -> int:
    from landcover.credentials import load_credentials
    from landcover.s3fetch import S3Fetcher
    from landcover.search import get_scene_table

    from .water import backfill_water, backfill_plan

    cfg = load_config(args.config)
    plan = [p for p in backfill_plan(cfg, args.tiles) if not args.months or p[2] in args.months]
    summary = backfill_water(plan, get_scene_table, S3Fetcher(load_credentials(args.profile)), cfg,
                             force=args.force, keep_raw=args.keep_raw)
    return 1 if summary.failed else 0


def run_report(args) -> int:
    from .paths import report_json_path, report_md_path
    from .report import build_report

    cfg = load_config(args.config)
    tiles = args.tiles or [*cfg.tiles.train, *cfg.tiles.holdout]
    try:
        rep = build_report(tiles, cfg, args.months, previews=not args.no_previews)
    except FileNotFoundError as e:
        log.error("report failed: %s (run the `labels` command first)", e)
        return 1
    log.info("report written to %s and %s (%d previews)", report_json_path(), report_md_path(), len(rep["previews"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.storage:
        os.environ["LANDCOVER_STORAGE"] = str(args.storage)
    if args.command == "water":
        return run_water(args)
    if args.command == "report":
        return run_report(args)
    from .labels import build_labels
    from .osm import OsmError

    cfg = load_config(args.config)
    tiles = args.tiles or [*cfg.tiles.train, *cfg.tiles.holdout]
    failed = []
    for t in tiles:
        try:
            status = build_labels(t, cfg, args.months, force=args.force)
            log.info("%s: months %s", t, ", ".join(f"{m:02d} {v}" for m, v in status.items()))
            if "no_sidecar" in status.values():
                log.error("%s: SCL water share missing for months %s; run the 'water' command", t,
                          [m for m, v in status.items() if v == "no_sidecar"])
                failed.append(t)
        except (OsmError, FileNotFoundError) as e:
            log.error("%s: %s", t, e)
            failed.append(t)
    if args.preview and tiles[0] not in failed:
        from .preview import preview_png
        preview_png(tiles[0], cfg, args.preview_month, args.preview, tuple(args.window) if args.window else None)
        log.info("preview written to %s", args.preview)
    if failed:
        log.error("labels failed for: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
