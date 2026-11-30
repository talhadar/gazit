"""Crop already-built composites to a pixel window.

    uv run python -m landcover.crop -i data/composites/36RUV/36RUV_202103.tif --window 4000 4000 1024 1024

Writes ``<stem>_win<col>_<row>_<w>x<h>.tif`` (+ ``.stats.json``) beside each input, or in ``--out-dir``;
the same name ``landcover composite --window`` uses. The window is (col, row, width, height) in pixels of
the input image, clipped to its extent.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window as RioWindow, transform as window_transform

from .composite_core import QUALITY_CLEAN, QUALITY_FALLBACK, QUALITY_NODATA
from .composite_io import BAND_NAMES, _write_cog, clip_window
from .paths import Window
from .storage import STORAGE_ENV, Ref, as_ref

log = logging.getLogger("landcover.crop")


def cropped_name(stem: str, window: Window) -> str:
    return "{}_win{}_{}_{}x{}.tif".format(stem, *window)


def crop_composite(src: Ref | str | Path, window: Window, out_dir: Ref | str | Path | None = None,
                   force: bool = False) -> Ref:
    """Crop one composite COG to ``window``; returns the output ref (existing one is kept unless force)."""
    src = as_ref(src)
    with src.read() as src_path, rasterio.open(src_path) as ds:
        win = clip_window(window, (ds.height, ds.width))
        stem = src.name[: len(src.name) - len(src.suffix)]
        out = (as_ref(out_dir) if out_dir else src.parent) / cropped_name(stem, win)
        if out.exists() and not force:
            log.info("%s exists, skipping (use --force to overwrite)", out)
            return out
        c, r, w, h = win
        stack = ds.read(window=RioWindow(c, r, w, h))
        transform = window_transform(RioWindow(c, r, w, h), ds.transform)
        crs = ds.crs
        n_bands = ds.count
    stats = _stats(src, stack[-1])
    out.with_suffix(".stats.json").write_json(stats, indent=1)  # stats first, the tif is the done marker
    _write_cog(out, stack, transform, crs, names=BAND_NAMES if n_bands == len(BAND_NAMES) else None)
    log.info("%s -> %s (%dx%d px)", src.name, out, w, h)
    return out


def _stats(src: Ref, quality: np.ndarray) -> dict:
    """Source scene counts (if its stats file exists) with percentages recomputed on the crop."""
    p = src.with_suffix(".stats.json")
    st = p.read_json() if p.exists() else {}
    n = quality.size
    for key, code in (("pct_clean", QUALITY_CLEAN), ("pct_fallback", QUALITY_FALLBACK),
                      ("pct_nodata", QUALITY_NODATA)):
        st[key] = round(100 * float((quality == code).sum()) / n, 3)
    return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m landcover.crop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", type=Path, help="storage.yaml (default: $LANDCOVER_STORAGE)")
    ap.add_argument("--image", "-i", nargs="+", required=True,
                    help="composite .tif file(s): local paths or s3:// URIs")
    ap.add_argument("--window", nargs=4, type=int, required=True, metavar=("COL", "ROW", "W", "H"))
    ap.add_argument("--out-dir", help="default: beside each input")
    ap.add_argument("--force", action="store_true", help="overwrite existing crops")
    args = ap.parse_args(argv)
    if args.storage:
        os.environ[STORAGE_ENV] = str(args.storage)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failed = 0
    for img in args.image:
        try:
            crop_composite(img, tuple(args.window), args.out_dir, args.force)
        except Exception as e:  # keep going; report at the end
            log.error("%s failed: %s", img, e)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
