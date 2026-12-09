"""The ``landcover-v3`` command line.

    landcover-v3 [--storage PATH] composites build [-c CONFIG] [--tile T ...] [--month YYYY-MM ...]
    landcover-v3 [--storage PATH] composites check [-c CONFIG] [--tile T ...] [--month YYYY-MM ...]
    landcover-v3 [--storage PATH] osm fetch [-c CONFIG]
    landcover-v3 [--storage PATH] labels build [-c CONFIG] [--tile T ...] [--force]
    landcover-v3 [--storage PATH] labels report [-c CONFIG] [--tile T ...]
    landcover-v3 [--storage PATH] sample [-c CONFIG] [--tile T ...] [--force | --backfill KEY] [--workers N]
    landcover-v3 [--storage PATH] train --mode single [-c CONFIG] [--samples KEY]
    landcover-v3 [--storage PATH] predict --mode single --run RUN --tile T --month YYYY-MM [-c CONFIG]
    landcover-v3 [--storage PATH] evaluate --mode single --run RUN [--tile T ...] [-c CONFIG]
    landcover-v3 [--storage PATH] compare-v2 --mode single --run RUN --v2-maps DIR [--tile T ...] [-c CONFIG]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .features import MODES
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

    osm = sub.add_parser("osm", help="Pinned OpenStreetMap extracts")
    osub = osm.add_subparsers(dest="action", required=True)
    sp = osub.add_parser("fetch", help="Download and pin the Geofabrik extracts (no re-download once pinned)")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)

    lab = sub.add_parser("labels", help="OSM label rasters")
    lsub = lab.add_subparsers(dest="action", required=True)
    sp = lsub.add_parser("build", help="Write the label raster and preview of each tile (needs `osm fetch`)")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="restrict to this tile (repeatable); default: all tiles of the config")
    sp.add_argument("--force", action="store_true", help="rebuild even if up to date")
    sp = lsub.add_parser("report", help="Label coverage report (JSON + Markdown) and previews of built label rasters")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="restrict to this tile (repeatable); default: all tiles of the config")

    sp = sub.add_parser("sample", help="Draw the class-balanced training samples (rows + single features)")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="training tile to sample (repeatable); default: all training tiles")
    sp.add_argument("--force", action="store_true", help="redraw even if the sample set exists")
    sp.add_argument("--workers", type=int, default=1, help="sample this many tiles in parallel (default 1)")
    sp.add_argument("--backfill", metavar="KEY",
                    help="add the missing seasonal/yearly features to the existing sample set KEY (keeps its rows)")

    sp = sub.add_parser("train", help="Train one LightGBM model on a sample set")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--mode", choices=MODES, required=True)
    sp.add_argument("--samples", help="sample set key (default: the set the config and built labels give)")

    sp = sub.add_parser("predict", help="Predict one tile-month into a 5-class map")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--mode", choices=MODES, required=True)
    sp.add_argument("--run", required=True, help="run id of the trained model")
    sp.add_argument("--tile", required=True, type=_tile)
    sp.add_argument("--month", required=True, type=_month, metavar="YYYY-MM")

    sp = sub.add_parser("evaluate", help="Predict the holdout tiles for every month, score them and check the gates")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--mode", choices=MODES, required=True)
    sp.add_argument("--run", required=True, help="run id of the trained model")
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="holdout tile to evaluate (repeatable); default: all holdout tiles")

    sp = sub.add_parser("compare-v2", help="Score existing v2 class maps against the v3 labels next to a v3 run, "
                                           "on collapsed classes (building + other_human_made = human_made)")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    sp.add_argument("--mode", choices=MODES, required=True)
    sp.add_argument("--run", required=True, help="run id of the trained v3 model")
    sp.add_argument("--v2-maps", type=Path, required=True,
                    help="folder with v2 class maps named <tile>_<YYYYMM>*class*.tif (searched recursively)")
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="holdout tile to compare (repeatable); default: all holdout tiles")

    sp = sub.add_parser("compare-modes", help="Score the single, seasonal and yearly runs on identical holdout pixels "
                                              "and flag a mode with no gain over single")
    sp.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    for m in MODES:
        sp.add_argument(f"--{m}-run", dest=f"{m}_run", required=(m == "single"), help=f"run id of the trained {m} model")
    sp.add_argument("--tile", dest="tiles", type=_tile, action="append",
                    help="holdout tile to compare (repeatable); default: all holdout tiles")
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


def run_osm_fetch(cfg: Config, args: argparse.Namespace) -> int:
    from .osm import fetch_extracts

    for e in fetch_extracts(cfg):
        print(f"{e.region} {e.date} sha256={e.sha256}")
    return 0


def run_labels_build(cfg: Config, args: argparse.Namespace) -> int:
    from .labels import build_tile_labels, label_fingerprint
    from .osm import (TileOutsideCoverage, ensure_agricultural_features, ensure_building_features, ensure_other_features,
                      ensure_other_natural_features,
                      ensure_water_features, pinned_extracts, uncovered_tiles)

    tiles = args.tiles or cfg.tiles.all
    extracts = pinned_extracts(cfg)
    print(f"label fingerprint {label_fingerprint(cfg, extracts)}")
    ensure_building_features(cfg, tiles, extracts)   # one pass per extract for all tiles still uncached
    ensure_other_features(cfg, tiles, extracts)
    ensure_agricultural_features(cfg, tiles, extracts)
    ensure_other_natural_features(cfg, tiles, extracts)
    gaps = set(uncovered_tiles(cfg, tiles, extracts))   # reported per tile below; never guess their sea
    ensure_water_features(cfg, [t for t in tiles if t not in gaps], extracts)
    failed = 0
    for tile in tiles:
        try:
            r = build_tile_labels(cfg, tile, force=args.force)
        except (FileNotFoundError, TileOutsideCoverage) as e:   # no composite yet (no tile grid) / no OSM coverage
            print(f"{tile}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"{tile}: up to date" if r.skipped else
              f"{tile}: {r.building_px} building px, {r.partial_px} partial px, "
              f"{r.other_px} other_human_made px, {r.agricultural_px} agricultural px, {r.other_class_px} other px, {r.water_px} OSM water px")
    return 1 if failed else 0


def run_labels_report(cfg: Config, args: argparse.Namespace) -> int:
    from .paths import label_report_path
    from .report import render_markdown, write_report

    rep = write_report(cfg, args.tiles)
    print(render_markdown(rep))
    print(f"report: {label_report_path('.json')} , {label_report_path('.md')}")
    return 1 if any(t["status"] != "ok" for t in rep["tiles"]) else 0


def run_sample(cfg: Config, args: argparse.Namespace) -> int:
    from .sample import backfill_modes, build_samples

    if args.backfill:
        folder = backfill_modes(cfg, args.backfill, workers=args.workers)
    else:
        folder = build_samples(cfg, args.tiles, force=args.force, workers=args.workers)
    m = (folder / "manifest.json").read_json()
    print(f"sample set {m['key']}: {m['n_rows']} rows, {m['class_counts']}, labels {m['label_fingerprint']}")
    return 0


def run_train(cfg: Config, args: argparse.Namespace) -> int:
    from .sample import build_samples
    from .train import train_model

    key = args.samples or build_samples(cfg).name
    run = train_model(cfg, key, args.mode)
    print(f"run {run.name}")
    return 0


def run_predict(cfg: Config, args: argparse.Namespace) -> int:
    from .predict import predict_tile_month

    y, m = args.month
    print(predict_tile_month(args.run, args.tile, y, m, args.mode))
    return 0


def run_evaluate(cfg: Config, args: argparse.Namespace) -> int:
    from .evaluate import evaluate_run
    from .paths import evaluation_path

    rep = evaluate_run(cfg, args.run, args.tiles, args.mode)
    for tile, t in rep["tiles"].items():
        print(f"{tile}: macro-F1 {t['macro_f1']:.3f}" if t["macro_f1"] is not None else f"{tile}: macro-F1 -")
        for k, g in t["gates"].items():
            v = "-" if g["value"] is None else f"{g['value']:.3f}"
            print(f"  {k}: {v} (>= {g['threshold']}) {g['status']}")
        if t["insufficient"]:
            print(f"  insufficient classes (not scored): {', '.join(t['insufficient'])}")
    print("PASS" if rep["passed"] else "NOT PASSED")
    print(f"report: {evaluation_path(rep['run'], '.json')} , {evaluation_path(rep['run'], '.md')}")
    return 0 if rep["passed"] else 1


def run_compare_v2(cfg: Config, args: argparse.Namespace) -> int:
    from .compare_v2 import CLASSES, compare_v2
    from .paths import evaluation_path

    rep = compare_v2(cfg, args.run, args.v2_maps, args.tiles, args.mode)
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for tile, t in {**rep["tiles"], "all holdout tiles": rep["overall"]}.items():
        a, b = (t["v2"], t["v3"])
        print(f"{tile}: macro-F1 v2 {f(a['macro_f1'])} v3 {f(b['macro_f1'])}")
        for c in CLASSES:
            x, y = a["classes"][c], b["classes"][c]
            if "insufficient" in (x["status"], y["status"]):
                print(f"  {c}: insufficient")
            else:
                print(f"  {c}: precision v2 {f(x['precision'])} v3 {f(y['precision'])}, F1 v2 {f(x['f1'])} v3 {f(y['f1'])}")
        if t.get("missing_months"):
            print(f"  missing v2 maps (not scored): {', '.join(t['missing_months'])}")
    print(f"report: {evaluation_path(rep['run'], '.v2-comparison.json')} , {evaluation_path(rep['run'], '.v2-comparison.md')}")
    return 0


def run_compare_modes(cfg: Config, args: argparse.Namespace) -> int:
    from .compare_modes import comparison_path, compare_modes

    runs = {m: getattr(args, f"{m}_run") for m in MODES if getattr(args, f"{m}_run")}
    rep = compare_modes(cfg, runs, args.tiles)
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for tile, t in {**rep["tiles"], "all holdout tiles": {"modes": rep["overall"]}}.items():
        print(f"{tile}: " + ", ".join(f"{m} macro-F1 {f(s['macro_f1'])} agri precision {f(s['classes']['agricultural'].get('precision'))}"
                                      for m, s in t["modes"].items()))
    for m, v in rep["verdicts"].items():
        print(f"{m}: {'NO GAIN' if v['status'] == 'no_gain' else v['status']} vs single")
    print(f"report: {comparison_path(rep['runs'], '.json')} , {comparison_path(rep['runs'], '.md')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.storage:
        os.environ[STORAGE_ENV] = str(args.storage)
    try:
        storage()
        cfg = load_config(args.config)
        if args.command == "composites":  # validates --tile / --month against the config
            if not cfg.tile_months(args.tiles, args.months):
                print("error: nothing selected", file=sys.stderr)
                return 2
        elif args.command == "predict":
            if args.tile not in cfg.tiles.all or args.month not in cfg.window.months():
                raise ValueError(f"{args.tile} {args.month} is not a tile-month of the config")
        elif args.command in ("evaluate", "compare-v2", "compare-modes"):
            bad = [t for t in args.tiles or [] if t not in cfg.tiles.holdout]
            if bad:
                raise ValueError(f"not holdout tiles of the config: {bad}")
        elif args.command == "labels":
            unknown = [t for t in args.tiles or [] if t not in cfg.tiles.all]
            if unknown:
                raise ValueError(f"tiles not in the config: {unknown}")
    except Exception as e:  # no/forbidden storage, invalid or missing config, bad selection
        print(f"error: {e}", file=sys.stderr)
        return 2
    from .osm import ExtractsNotFetched
    run = {("composites", "build"): run_composites_build, ("composites", "check"): run_composites_check,
           ("osm", "fetch"): run_osm_fetch, ("labels", "build"): run_labels_build,
           ("labels", "report"): run_labels_report,
           ("sample", None): run_sample, ("train", None): run_train, ("predict", None): run_predict,
           ("evaluate", None): run_evaluate, ("compare-v2", None): run_compare_v2,
           ("compare-modes", None): run_compare_modes}[(args.command, getattr(args, "action", None))]
    try:
        return run(cfg, args)
    except ExtractsNotFetched as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
