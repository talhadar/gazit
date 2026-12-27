"""Single CLI entry point: landcover <subcommand> --tiles ... --year ... --config ..."""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__
from .aoi import EVERY_MONTHS_CHOICES
from .config import Config, load_config, validate_tile
from .logging_setup import setup_logging
from .paths import location, storage
from .storage import STORAGE_ENV, Ref, StorageNotConfigured

log = logging.getLogger("landcover")

SUBCOMMANDS = {
    "search": "Search CDSE for Sentinel-2 L2A scenes and save the scene table",
    "composite": "Build monthly cloud-filled composites",
    "labels": "Build weak training labels",
    "sample": "Sample training pixels and compute features",
    "train": "Train the classifier",
    "evaluate": "Evaluate predictions on held-out tiles (default) and the hand-checked test set",
    "predict": "Run windowed inference on full tiles",
}
CHECK_HELP = "Check that the training, holdout and Gaza composites resolve through the storage layer"
WC_HELP = "Compare a class map (single-image, seasonal or refined) with ESA WorldCover 2021, per WorldCover class"
MOSAIC_HELP = "Plan or build polygon-cropped monthly mosaics of cached composites for an area of interest"


def _tile(s: str) -> str:
    try:
        return validate_tile(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def _positive_int(s: str) -> int:
    try:
        value = int(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="landcover", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, help_ in SUBCOMMANDS.items():
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("--config", "-c", type=Path, required=True, help="YAML config file")
        sp.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
        sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE",
                        help="MGRS tiles (default: training tiles from config)")
        sp.add_argument("--year", "-y", type=int, help="Year (default: from config)")
        sp.add_argument("--verbose", "-v", action="store_true")
        if name == "composite":
            sp.add_argument("--months", "-m", nargs="+", type=int, choices=range(1, 13),
                            metavar="M", help="months 1-12 (default: all)")
            sp.add_argument("--keep-raw", action="store_true",
                            help="do not delete raw band files after each composite")
            sp.add_argument("--window", nargs=4, type=int, metavar=("COL", "ROW", "W", "H"),
                            help="10 m pixel window of the tile: the whole scenes are still downloaded and "
                                 "composited, but only this window is saved (as <tile>_YYYYMM_win...tif)")
            sp.add_argument("--plain-name", action="store_true",
                            help="with --window: save as <tile>_YYYYMM.tif instead of <tile>_YYYYMM_win...tif")
            sp.add_argument("--profile", help="CDSE credentials profile (else env vars)")
            sp.add_argument("--download-workers", type=int, choices=range(1, 5),
                            help="maximum simultaneous CDSE file downloads (default: 4)")
            sp.add_argument("--cog-threads", type=_positive_int,
                            help="threads for lossless GeoTIFF encoding (default: 4)")
        if name == "predict":
            sp.add_argument("--months", "-m", nargs="+", type=int, choices=range(1, 13), metavar="M",
                            help="predict month M from the 12 composites ending at M (earlier months "
                                 "come from the previous year); default: one annual map")
        if name in ("predict", "evaluate"):
            sp.add_argument("--run", required=True, metavar="RUN", help="trained run: a run id or full URI")
        if name == "predict":
            sp.add_argument("--workers", type=int, help="worker processes (default: min(cores-2, 8))")
            sp.add_argument("--force", action="store_true", help="overwrite existing predictions")
            sp.add_argument("--confidence", choices=["max", "margin"],
                            help="also write a confidence COG (max probability or top-two margin)")
        if name in ("search", "labels"):
            sp.add_argument("--force", action="store_true",
                            help="re-query the catalogue / rebuild labels even if outputs exist")
        if name == "train":
            sp.add_argument("--baseline", metavar="RUN",
                            help="earlier run (id or URI); writes comparison.json of before/after CV metrics")
    sp = sub.add_parser("check-composites", help=CHECK_HELP, description=CHECK_HELP)
    sp.add_argument("--config", "-c", type=Path, required=True, help="YAML config file")
    sp.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    sp.add_argument("--verbose", "-v", action="store_true")
    sp = sub.add_parser("worldcover-compare", help=WC_HELP, description=WC_HELP)
    sp.add_argument("--classmap", required=True, help="class map COG (path or s3:// URI); its .json is read for the codes")
    sp.add_argument("--baseline", help="a second class map to compare against (shows side-by-side shares and change)")
    sp.add_argument("--classmap-json", help="metadata json of --classmap (default: next to the map)")
    sp.add_argument("--baseline-json", help="metadata json of --baseline (default: next to the map)")
    sp.add_argument("--out-dir", type=Path, required=True, help="folder for worldcover_compare.json and .md")
    sp.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    sp.add_argument("--verbose", "-v", action="store_true")
    sp = sub.add_parser("mosaic", help=MOSAIC_HELP, description=MOSAIC_HELP)
    sp.add_argument("--config", "-c", type=Path, required=True, help="YAML config file")
    sp.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    sp.add_argument("--area", required=True, help="GeoJSON file (path or s3:// URI) with the area of interest")
    sp.add_argument("--from", dest="date_from", metavar="MONTH",
                    help="first month, YYYY-MM[-DD] (default: 2020-01)")
    sp.add_argument("--to", dest="date_to", required=True, metavar="MONTH",
                    help="end month, YYYY-MM[-DD]; a cutoff, built only if it is on the schedule")
    sp.add_argument("--name", help="area name (made folder-safe)")
    sp.add_argument("--every", type=int, choices=EVERY_MONTHS_CHOICES, default=1, metavar="{1,6,12}",
                    help="months between composites: 1 = monthly (default), 6 = Jan/Jul, 12 = Jan only")
    sp.add_argument("--plan", action="store_true",
                    help="print the tile-by-month plan as JSON and exit")
    sp.add_argument("--out-dir", help="results folder, local path or s3:// prefix (default: the jobs location/<name>)")
    sp.add_argument("--no-mask", action="store_true",
                    help="keep imagery outside the polygon (default: reflectance 0, quality 2)")
    sp.add_argument("--buffer", type=int, default=0, metavar="PX",
                    help="extra 10 m pixels of imagery around the polygon bounding box (default 0)")
    sp.add_argument("--download", action="store_true",
                    help="first build the tile composites that are not cached yet")
    sp.add_argument("--profile", help="CDSE credentials profile for --download (else env vars)")
    sp.add_argument("--classify", action="store_true",
                    help="also classify each month (needs --model-run and --model-config)")
    sp.add_argument("--model-kind", choices=["single", "yearly"], default="single",
                    help="single-image v2 (default) or rolling 12-month v1 model")
    sp.add_argument("--model-run", metavar="RUN", help="trained run, id or URI (with --classify)")
    sp.add_argument("--model-config", type=Path, help="config the run was trained with (with --classify)")
    sp.add_argument("--refine-run", metavar="RUN",
                    help="stage-2 run (id or URI): also split human_made into building / other_human_made (experimental)")
    sp.add_argument("--builtup-config", type=Path, help="stage-2 config used with --refine-run")
    sp.add_argument("--lag-months", nargs="+", metavar="YYYYMM",
                    help="seasonal runs, with --classify: the lag composites' months in the run's lag-offset order "
                         "(M-3, M-6, M-9, or their +-1 month fallbacks); the area must be a single month")
    sp.add_argument("--no-reuse", action="store_true",
                    help="with --classify: ignore the class map store, always classify, and overwrite the store entry")
    sp.add_argument("--no-publish", action="store_true",
                    help="with --classify: still read the class map store, but never write to it "
                         "(for months known to be incomplete)")
    sp.add_argument("--urban-greenery", action="store_true",
                    help="with --model-kind yearly: also write <name>_YYYYMM_urban_class.tif, the class map with "
                         "agriculture inside the built-up envelope relabelled other unless cultivated that year")
    sp.add_argument("--mosaic-cache", type=Path, metavar="DIR",
                    help="with --model-kind yearly: keep the window mosaics here for the following months "
                         "(only share it between runs of the same area and settings)")
    sp.add_argument("--verbose", "-v", action="store_true")
    return p


def run_mosaic(args: argparse.Namespace, cfg: Config | None = None) -> int:
    from .aoi import AoiError, build_plan, load_aoi
    from .paths import jobs_dir
    try:
        aoi = load_aoi(args.area)
        plan = build_plan(aoi, args.date_to, args.every, start=args.date_from, name=args.name)
    except (AoiError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in plan["warnings"]:
        log.warning("%s", w)
    if args.plan:
        json.dump(plan, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if not plan["months"]:
        print("error: nothing to build: the end month is before the first sample", file=sys.stderr)
        return 2
    name = plan["name"] or "area"
    target = location(args.out_dir) if args.out_dir else jobs_dir() / name
    out_dir = target.local_path()
    remote_out = None
    if out_dir is None:     # results go to S3: build in a local work folder, publish each month when it is done
        remote_out = target
        work_root = storage().resolved_cache_root / "mosaic-work"
        work_root.mkdir(parents=True, exist_ok=True)
        out_dir = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=work_root))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aoi.geojson").write_text(json.dumps(aoi.geojson()), encoding="utf-8")
    try:
        return _mosaic_months(args, cfg, aoi, plan, name, out_dir, remote_out)
    finally:
        if remote_out is not None:
            shutil.rmtree(out_dir, ignore_errors=True)


def _publish_staged(out_dir: Path, remote: Ref, prefixes: tuple[str, ...]) -> None:
    """Upload the files in ``out_dir`` whose name starts with one of ``prefixes`` to ``remote``, then drop them."""
    for f in sorted(out_dir.iterdir()):
        if f.is_file() and f.name.startswith(prefixes):
            with (remote / f.name).write() as dest:
                shutil.copyfile(f, dest)
            f.unlink()


def _mosaic_months(args: argparse.Namespace, cfg: Config | None, aoi, plan: dict, name: str, out_dir: Path,
                   remote_out: Ref | None) -> int:
    from .aoi import select_tiles, target_epsg
    from .mosaic import MosaicError, download_missing, mosaic_month, mosaic_name
    if args.model_kind == "yearly" and (not args.classify or args.lag_months or args.refine_run
                                         or args.builtup_config or args.download):
        print("error: --model-kind yearly requires --classify and cannot be combined with "
              "--lag-months, --refine-run, --builtup-config or --download", file=sys.stderr)
        return 2
    if args.urban_greenery and args.model_kind != "yearly":
        print("error: --urban-greenery needs --model-kind yearly", file=sys.stderr)
        return 2
    if remote_out is not None:
        _publish_staged(out_dir, remote_out, ("aoi.geojson",))
    if args.download:
        n = download_missing(plan, cfg, args.profile)
        log.info("requested %d tile-month composite(s)", n)
    wanted = {t["tile"] for t in plan["tiles"]["selected"]}
    tiles = [t for t in select_tiles(aoi.geometry, target=target_epsg(aoi.geometry)).selected if t.name in wanted]
    predictor = None
    buffer_px = None
    if (args.no_reuse or args.no_publish) and not args.classify:
        print("error: --no-reuse and --no-publish only apply with --classify", file=sys.stderr)
        return 2
    if args.classify:
        if not (args.model_run and args.model_config):
            print("error: --classify needs --model-run and --model-config", file=sys.stderr)
            return 2
        from .classify_month import PREDICT_BUFFER_PX, v2_predictor, yearly_predictor
        try:
            if args.model_kind == "yearly":
                predictor, buffer_px = yearly_predictor(args.model_run, args.model_config)
            else:
                predictor = v2_predictor(args.model_run, args.model_config, refine_run=args.refine_run,
                                         builtup_config=args.builtup_config)
                buffer_px = PREDICT_BUFFER_PX
        except (OSError, ValueError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    lags = None
    if args.lag_months:
        if not args.classify:
            print("error: --lag-months only applies with --classify", file=sys.stderr)
            return 2
        if sum(not m["future"] for m in plan["months"]) != 1:
            print("error: --lag-months needs the area to be one month (--from and --to the same month)", file=sys.stderr)
            return 2
        if not all(re.fullmatch(r"\d{4}(0[1-9]|1[0-2])", x) for x in args.lag_months):
            print("error: --lag-months values must be YYYYMM", file=sys.stderr)
            return 2
        lags = [(int(x[:4]), int(x[4:])) for x in args.lag_months]
    failed = 0
    for m in plan["months"]:
        if m["future"]:
            continue
        out = out_dir / mosaic_name(name, m["year"], m["month"])
        try:
            if predictor:
                from .classify_month import classify_month
                assert buffer_px is not None
                yearly_months = None
                if args.model_kind == "yearly":
                    from .predict import window_months
                    yearly_months = window_months(m["year"], m["month"])
                res = classify_month(aoi.geometry, tiles, m["year"], m["month"], out_dir, name, predictor,
                                     model_run=args.model_run, refine_run=args.refine_run,
                                     reuse=not args.no_reuse, publish=not args.no_publish, lag_months=lags,
                                     yearly_months=yearly_months, buffer_px=buffer_px,
                                     urban_greenery=args.urban_greenery, mosaic_cache=args.mosaic_cache)
                print(res.quality)
                print(res.class_map)
                if res.urban_class_map:
                    print(res.urban_class_map)
                continue
            res = mosaic_month(aoi.geometry, tiles, m["year"], m["month"], out,
                               mask=not args.no_mask, buffer_px=args.buffer)
        except (MosaicError, OSError, RuntimeError) as e:
            log.error("%d-%02d failed: %s", m["year"], m["month"], e)
            failed += 1
            continue
        finally:
            if remote_out is not None:
                _publish_staged(out_dir, remote_out, (f"{name}_{m['year']}{m['month']:02d}",))
        print(res.image)
    return 1 if failed else 0


def run_stage(name: str, cfg: Config, tiles: list[str], year: int, force: bool = False,
              months: list[int] | None = None, profile: str | None = None,
              keep_raw: bool = False, run: str | None = None, workers: int | None = None,
              confidence: str | None = None, baseline: str | None = None,
              window: tuple[int, int, int, int] | None = None, plain_name: bool = False, *,
              download_workers: int | None = None, cog_threads: int | None = None) -> int:
    log.info("stage=%s year=%d tiles=%d config_hash=%s", name, year, len(tiles), cfg.hash())
    if name == "search":
        from .search import get_scene_table
        for tile in tiles:
            get_scene_table(tile, year, force=force)
        return 0
    if name == "composite":
        from .composite_run import run_composites
        from .credentials import load_credentials
        from .s3fetch import S3Fetcher
        from .search import get_scene_table
        fetcher = S3Fetcher(load_credentials(profile))
        summary = run_composites(tiles, year, lambda t: get_scene_table(t, year), fetcher, cfg,
                                 months=months, keep_raw=keep_raw, window=window, plain_name=plain_name,
                                 download_workers=download_workers, cog_threads=cog_threads)
        return 1 if summary.failed else 0
    if name == "labels":
        from .labels import build_labels
        for tile in tiles:
            build_labels(tile, year, cfg, force=force)
        return 0
    if name == "sample":
        from .sample import build_sample_table
        build_sample_table(tiles, year, cfg)
        return 0
    if name == "train":
        from .train import train_model
        train_model(year, cfg, baseline=baseline)
        return 0
    if name == "predict":
        from .predict import predict_tile
        for tile in tiles:
            for month in (months or [None]):
                predict_tile(tile, year, cfg, run, workers=workers, force=force,
                             confidence=confidence, month=month)
        return 0
    if name == "evaluate":
        from .evaluate import evaluate
        evaluate(tiles, year, cfg, run)
        return 0
    log.warning("stage %r is not implemented yet", name)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.storage:
        os.environ[STORAGE_ENV] = str(args.storage)  # also inherited by subprocesses
    try:
        storage()
    except StorageNotConfigured as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.command == "worldcover-compare":
        from .worldcover_compare import run as wc_run, to_markdown
        try:
            rep = wc_run(args.classmap, args.baseline, args.out_dir, args.classmap_json, args.baseline_json)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(to_markdown(rep["candidate"], rep.get("baseline")))
        return 0
    try:
        cfg = load_config(args.config)
    except Exception as e:  # invalid or missing config
        print(f"error: invalid config {args.config}: {e}", file=sys.stderr)
        return 2
    if args.command == "mosaic":
        return run_mosaic(args, cfg)
    if args.command == "check-composites":
        from .composite_check import check_composites, report
        res = check_composites(cfg)
        print(report(res))
        return 0 if res.ok else 1
    tiles = args.tiles or (cfg.tiles.holdout if args.command == "evaluate" else cfg.tiles.train)
    year = args.year or cfg.year
    for i, tile in enumerate(tiles, 1):
        log.info("[%d/%d] tile %s", i, len(tiles), tile)
    return run_stage(args.command, cfg, tiles, year, force=getattr(args, "force", False),
                     months=getattr(args, "months", None), profile=getattr(args, "profile", None),
                     keep_raw=getattr(args, "keep_raw", False),
                     run=getattr(args, "run", None), workers=getattr(args, "workers", None),
                     confidence=getattr(args, "confidence", None),
                     baseline=getattr(args, "baseline", None),
                     window=tuple(args.window) if getattr(args, "window", None) else None,
                     plain_name=getattr(args, "plain_name", False),
                     download_workers=getattr(args, "download_workers", None),
                     cog_threads=getattr(args, "cog_threads", None))


if __name__ == "__main__":
    sys.exit(main())
