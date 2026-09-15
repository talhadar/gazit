#!/usr/bin/env python
"""Phase 1 verification: confirm the source.coop data source ground truth.

Probes the live endpoint with unsigned/public access and reports:
  - the confirmed S3 endpoint + bucket path for landcovernet_af (v1.0),
  - whether a STAC catalog exists (it does not; enumeration is by S3 prefix),
  - real chip ids, their per-date Sentinel-2 folders, and the band asset keys
    available for at least one chip, plus the chip's label raster.

Run:  .venv/bin/python verify_source.py
"""

from __future__ import annotations

import rasterio

from lcn import source
from lcn import s3


def main() -> None:
    client = s3.make_client()

    print("=" * 68)
    print("LandCoverNet Africa v1.0 — source verification")
    print("=" * 68)
    print(f"Endpoint : {source.S3_ENDPOINT}")
    print(f"Bucket   : {source.S3_BUCKET}")
    print(f"Root     : {source.AF_ROOT_PREFIX}")
    print(f"STAC catalog present: {source.HAS_STAC_CATALOG} "
          f"(enumeration is by S3 prefix traversal)")

    # 1) tiles
    tiles = s3.list_tiles(client)
    print(f"\nTiles found: {len(tiles)}")
    print(f"  first few: {tiles[:5]}")

    tile = tiles[0]

    # 2) chips in the first tile
    chips = s3.list_chips(client, tile)
    print(f"\nChips in tile {tile}: {len(chips)} -> {chips[:8]}{' ...' if len(chips) > 8 else ''}")

    chip = chips[0]

    # 3) per-date Sentinel-2 source folders for that chip
    dates = s3.list_dates(client, tile, chip)
    print(f"\nSentinel-2 dates for chip {tile}/{chip}: {len(dates)}")
    print(f"  range: {dates[0]} .. {dates[-1]}")
    print(f"  first few: {dates[:4]}")

    # 4) band asset keys available on one date
    date = dates[0]
    assets = s3.list_date_assets(client, tile, chip, date)
    print(f"\nAsset bands present on {tile}/{chip}/{date}: {sorted(assets)}")
    have = [b for b in source.DOWNLOAD_BANDS if b in assets]
    missing = [b for b in source.DOWNLOAD_BANDS if b not in assets]
    print(f"  needed bands present : {have}")
    print(f"  needed bands missing : {missing or 'none'}")
    print("  example key:")
    print(f"    {source.band_key(tile, chip, date, 'B02')}")

    # 5) the chip-level label raster — confirm it exists and is readable
    lkey = source.label_key(tile, chip)
    print(f"\nLabel raster key: {lkey}")
    with rasterio.open(source.https_url(lkey)) as ds:
        print(f"  size {ds.width}x{ds.height}  dtype {ds.dtypes[0]}  "
              f"crs {ds.crs}  nodata {ds.nodata}")

    ok = (len(tiles) > 0 and len(chips) > 0 and len(dates) > 0 and not missing)
    print("\n" + ("OK: source verified — later stages can traverse real paths."
                  if ok else "PROBLEM: verification incomplete, see above."))


if __name__ == "__main__":
    main()
