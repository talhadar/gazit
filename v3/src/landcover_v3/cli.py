"""The ``landcover-v3`` command line.

    landcover-v3 [--storage PATH] composites build [-c CONFIG] [--tile T ...] [--month YYYY-MM ...]
    landcover-v3 [--storage PATH] composites check [-c CONFIG] [--tile T ...] [--month YYYY-MM ...]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .config import Config, load_config, parse_month, validate_tile
from .logging_setup import setup_logging
from .paths import V3_ROOT, storage
from .storage import STORAGE_ENV

log = logging.getLogger("landcover_v3.cli")
DEFAULT_CONFIG = V3_ROOT / "configs" / "v3.yaml"


def _tile(s: str) -> str:
    try:
        return validate_tile(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _month(s: str) -> tuple[int, int]:
    try:
        return parse_month(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="landcover-v3", description="v3 one-stage land-cover pipeline")
    p.add_argument("--version", action="version", version=f"landcover-v3 {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--storage", type=Path,
                   help=f"storage.yaml (default: ${STORAGE_ENV}, else local files under v3/data)")
    sub = p.add_subparsers(dest="command", required=True)

    comp = sub.add_parser("composites", help="Build and check the monthly Sentinel-2 composites")
    csub = comp.add_subparsers(dest="action", required=True)
    for name, help_ in (("build", "Build missing tile-month composites (restartable, idempotent)"),
                        ("check", "List missing or invalid tile-month composites")):
        sp = csub.add_parser(name, help=help_, description=help_)
        sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
        sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                        help="restrict to this tile (repeatable); default: all tiles of the config")
        sp.add_argument("--month", dest="months", type=_month, action="append", metavar="YYYY-MM",
                        help="restrict to this month (repeatable); default: the whole window")
        if name == "build":
            sp.add_argument("--keep-raw", action="store_true", help="keep raw band downloads")
            sp.add_argument("--profile", help="CDSE credentials profile (default: CDSE_S3_* env vars / .env)")
    return p


def _scenes_for(cfg: Config):
    from .search import get_scene_table

    def scenes_for(tile: str):
        return [s for y in cfg.window.years() for s in get_scene_table(tile, y)]
    return scenes_for


def run_composites_build(cfg: Config, args: argparse.Namespace) -> int:
    from .composite_run import run_composites
    from .credentials import load_credentials
    from .s3fetch import S3Fetcher

    items = cfg.tile_months(args.tiles, args.months)
    log.info("composites build: %d tile-months, config_hash=%s", len(items), cfg.hash())
    fetcher = S3Fetcher(load_credentials(args.profile))
    summary = run_composites(items, _scenes_for(cfg), fetcher, cfg, keep_raw=args.keep_raw)
    return 1 if summary.failed else 0


def run_composites_check(cfg: Config, args: argparse.Namespace) -> int:
    from .composite_check import check_composites, report

    res = check_composites(cfg, args.tiles, args.months)
    print(report(res))
    return 0 if res.ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.storage:
        os.environ[STORAGE_ENV] = str(args.storage)
    try:
        storage()
        cfg = load_config(args.config)
        items = cfg.tile_months(args.tiles, args.months)  # validates --tile / --month against the config
    except Exception as e:  # no/forbidden storage, invalid or missing config, bad selection
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not items:
        print("error: nothing selected", file=sys.stderr)
        return 2
    return {"build": run_composites_build, "check": run_composites_check}[args.action](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
