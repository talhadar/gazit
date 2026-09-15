#!/usr/bin/env python
"""Phase 2 CLI: scoped, resumable download of LandCoverNet Africa v1.0.

Fetches only the 6 Sentinel-2 bands (B02, B03, B04, B08, B11 + SCL) and the
chip label raster, scoped to `landcovernet_af_v1`. Resumable: already-present
complete files are skipped, so re-running is a no-op.

Examples
--------
    # one tile, first chip only — quick validation of the full path
    .venv/bin/python download.py --tile-limit 1 --chip-limit 1

    # everything (Africa v1: ~66 tiles / 1980 chips) into ./data
    .venv/bin/python download.py

    # a specific tile/chip
    .venv/bin/python download.py --tile 28QDE --chip 00
"""

from __future__ import annotations

import argparse

from lcn import download
from lcn import s3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=download.DEFAULT_DATA_ROOT,
                   help="local root to mirror downloads into (default: data/)")
    p.add_argument("--tile", help="download only this MGRS tile id")
    p.add_argument("--chip", help="download only this chip (requires --tile)")
    p.add_argument("--tile-limit", type=int, default=None,
                   help="cap number of tiles (for validation runs)")
    p.add_argument("--chip-limit", type=int, default=None,
                   help="cap chips per tile (for validation runs)")
    p.add_argument("-q", "--quiet", action="store_true", help="less output")
    args = p.parse_args()

    verbose = not args.quiet

    if args.chip and not args.tile:
        p.error("--chip requires --tile")

    if args.tile and args.chip:
        client = s3.make_client()
        counts = download.download_chip(client, args.tile, args.chip,
                                        args.data_root, verbose=verbose)
        print(f"\nTOTAL downloaded={counts['downloaded']} "
              f"skipped={counts['skipped']} missing={counts['missing']}")
    elif args.tile:
        client = s3.make_client()
        download.download_tile(client, args.tile, args.data_root,
                               chip_limit=args.chip_limit, verbose=verbose)
    else:
        download.download_all(args.data_root,
                              tile_limit=args.tile_limit,
                              chip_limit=args.chip_limit,
                              verbose=verbose)


if __name__ == "__main__":
    main()
