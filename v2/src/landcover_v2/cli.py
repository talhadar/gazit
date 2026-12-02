"""landcover_v2 sample | train | predict   (single-image model; v1 is untouched)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from landcover.cli import _tile
from landcover.config import load_config
from landcover.logging_setup import setup_logging

log = logging.getLogger("landcover_v2")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="landcover_v2", description=__doc__)
    p.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, help_ in {"sample": "Sample pixels from every monthly composite of the training tiles",
                        "train": "Train the single-image classifier",
                        "predict": "Classify one monthly composite",
                        "holdout": "Score a seasonal run on the holdout tiles, all 12 months of the year as anchors"}.items():
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("--config", "-c", type=Path, required=True)
        sp.add_argument("--verbose", "-v", action="store_true")
        if name in ("sample", "train"):
            sp.add_argument("--year", "-y", type=int, help="label/composite year (default: from config)")
        if name == "sample":
            sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE",
                            help="default: training tiles from config")
        if name == "train":
            sp.add_argument("--baseline", metavar="RUN", help="earlier v2 run (id or URI); writes comparison.json")
        if name == "holdout":
            sp.add_argument("--run", required=True, metavar="RUN", help="trained seasonal run: a run id or full URI")
            sp.add_argument("--year", "-y", type=int, help="composite year (default: from config)")
            sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="default: holdout tiles from config")
            sp.add_argument("--workers", type=int, default=1)
            sp.add_argument("--months", nargs="+", type=int, choices=range(1, 13), metavar="M",
                            help="only score these anchor months (default: all 12)")
        if name == "predict":
            sp.add_argument("--run", required=True, metavar="RUN", help="trained v2 run: a run id or full URI")
            sp.add_argument("--image", "-i", nargs="+", type=Path, required=True,
                            help="one or more monthly composite .tif files, predicted one after another")
            sp.add_argument("--month", "-m", type=int, choices=range(1, 13), metavar="M",
                            help="1-12 (default: read from each ..._YYYYMM.tif file name)")
            sp.add_argument("--window", nargs=4, type=int, metavar=("COL", "ROW", "W", "H"),
                            help="only predict this pixel window of the image")
            sp.add_argument("--lags", nargs="+", type=Path, metavar="TIF",
                            help="seasonal runs: the lag composites in the run's lag-offset order (M-3, M-6, M-9); "
                                 "needs exactly one --image (the anchor)")
            sp.add_argument("--out-dir", type=Path)
            sp.add_argument("--workers", type=int)
            sp.add_argument("--force", action="store_true")
            sp.add_argument("--confidence", choices=["max", "margin"])
            sp.add_argument("--classes-only", action="store_true",
                            help="write only the class map (no probability or confidence rasters)")
            sp.add_argument("--refine-run", metavar="RUN",
                            help="trained stage-2 run (id or URI): also split human_made into building / other_human_made")
            sp.add_argument("--builtup-config", "-b", type=Path, default=Path("v2/configs/builtup.yaml"),
                            help="stage-2 config (prediction thresholds); used with --refine-run")
    sp = sub.add_parser("builtup-labels", help="Build Overture-based building/other labels for tiles (stage 2)")
    sp.add_argument("--config", "-c", type=Path, required=True, help="stage-1 config (tiles, year)")
    sp.add_argument("--builtup-config", "-b", type=Path, default=Path("v2/configs/builtup.yaml"))
    sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="default: training tiles")
    sp.add_argument("--year", "-y", type=int)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--preview", type=Path, metavar="PNG", help="write composite | fraction | label picture (first tile)")
    sp.add_argument("--preview-month", type=int, default=6)
    sp.add_argument("--window", nargs=4, type=int, metavar=("COL", "ROW", "W", "H"), help="preview window")
    sp.add_argument("--verbose", "-v", action="store_true")
    sp = sub.add_parser("builtup-sample", help="Sample building/other human-made pixels from every monthly composite (stage 2)")
    sp.add_argument("--config", "-c", type=Path, required=True, help="stage-1 config (tiles, year, class mapping)")
    sp.add_argument("--builtup-config", "-b", type=Path, default=Path("v2/configs/builtup.yaml"))
    sp.add_argument("--tiles", "-t", nargs="+", type=_tile, metavar="TILE", help="default: training tiles")
    sp.add_argument("--year", "-y", type=int)
    sp.add_argument("--verbose", "-v", action="store_true")
    sp = sub.add_parser("builtup-train", help="Train the stage-2 building vs. other human-made model")
    sp.add_argument("--config", "-c", type=Path, required=True, help="stage-1 config (tiles, year, model settings)")
    sp.add_argument("--builtup-config", "-b", type=Path, default=Path("v2/configs/builtup.yaml"))
    sp.add_argument("--parent-run", metavar="RUN", required=True, help="the stage-1 v2 run (id or URI) this model refines")
    sp.add_argument("--year", "-y", type=int)
    sp.add_argument("--baseline", metavar="RUN", help="earlier stage-2 run (id or URI); writes comparison.json")
    sp.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.storage:
        os.environ["LANDCOVER_STORAGE"] = str(args.storage)
    try:
        from landcover.paths import storage
        from landcover.storage import StorageNotConfigured
        storage()
    except StorageNotConfigured as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"error: invalid config {args.config}: {e}", file=sys.stderr)
        return 2
    if args.command == "builtup-labels":
        from .builtup_config import load_builtup_config
        from .builtup_labels import build_builtup_labels, preview_png
        from .overture import OvertureError
        year, tiles = args.year or cfg.year, args.tiles or cfg.tiles.train
        bcfg = load_builtup_config(args.builtup_config)
        try:
            for t in tiles:
                build_builtup_labels(t, year, bcfg, force=args.force)
        except (OvertureError, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        if args.preview:
            preview_png(tiles[0], year, args.preview_month, args.preview,
                        tuple(args.window) if args.window else None)
    elif args.command == "builtup-sample":
        from .builtup_config import load_builtup_config
        from .builtup_sample import build_sample_table as build_builtup_table
        try:
            build_builtup_table(args.tiles or cfg.tiles.train, args.year or cfg.year,
                                load_builtup_config(args.builtup_config), cfg)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    elif args.command == "builtup-train":
        from .builtup_config import load_builtup_config
        from .builtup_train import train_stage2
        try:
            train_stage2(args.year or cfg.year, cfg, load_builtup_config(args.builtup_config), args.parent_run,
                         baseline=args.baseline)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    elif args.command == "sample":
        if cfg.seasonal:
            from .seasonal_sample import build_sample_table
        else:
            from .sample import build_sample_table
        build_sample_table(args.tiles or cfg.tiles.train, args.year or cfg.year, cfg)
    elif args.command == "holdout":
        from .seasonal_eval import agri_class, score_holdout, write_holdout_report
        year = args.year or cfg.year
        try:
            res = score_holdout(args.tiles or cfg.tiles.holdout, year, cfg, args.run, workers=args.workers,
                                 months=args.months)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(write_holdout_report(res, args.run, agri_class(cfg)))
    elif args.command == "train":
        from .train import train_model
        train_model(args.year or cfg.year, cfg, baseline=args.baseline)
    else:
        from .predict import predict_image
        refine = None
        if args.refine_run:
            from .builtup_config import load_builtup_config
            from .refine import refine_image
            bcfg = load_builtup_config(args.builtup_config)
            refine = lambda image: refine_image(  # noqa: E731
                image, cfg, bcfg, args.run, args.refine_run, month=args.month,
                window=tuple(args.window) if args.window else None, out_dir=args.out_dir,
                workers=args.workers, force=args.force, confidence=args.confidence,
                classes_only=args.classes_only, lags=args.lags)
        if args.lags and len(args.image) != 1:
            print("error: --lags takes exactly one --image (the anchor)", file=sys.stderr)
            return 2
        failed = []
        for i, image in enumerate(args.image, 1):
            log.info("[%d/%d] %s", i, len(args.image), image)
            try:
                if refine:
                    refine(image)
                    continue
                predict_image(image, cfg, args.run, month=args.month,
                              window=tuple(args.window) if args.window else None, out_dir=args.out_dir,
                              workers=args.workers, force=args.force, confidence=args.confidence,
                              classes_only=args.classes_only, lags=args.lags)
            except Exception as e:  # keep going; report at the end
                log.error("%s failed: %s", image, e)
                failed.append(image)
        if failed:
            print(f"{len(failed)} of {len(args.image)} images failed: {[str(f) for f in failed]}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
