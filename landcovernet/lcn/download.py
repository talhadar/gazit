"""Scoped, resumable download of LandCoverNet Africa v1.0 assets.

Pulls, over unsigned/public S3, only the assets the pipeline uses:
  - the 6 Sentinel-2 rasters per date (B02, B03, B04, B08, B11 + SCL), and
  - the chip-level annual land-cover label raster.

Scope is `landcovernet_af_v1` only (the sole dataset `lcn.source` describes).
Sentinel-1 / Landsat-8 modalities and all other bands are never fetched.

Resumable: before fetching, each object's size is compared against the S3
`ContentLength`; a local file that already matches is skipped, so an
interrupted run continues instead of restarting and a second run is a no-op.
Downloads land on a `.part` path first and are atomically renamed into place,
so a crash mid-transfer never leaves a truncated file that looks complete.

Local layout mirrors the S3 tree, minus the long shared root prefix:
    <data_root>/<TILE>/<CHIP>/S2/<TILE>_<CHIP>_<DATE>/<...>_B02_10m.tif
    <data_root>/<TILE>/<CHIP>/<TILE>_<CHIP>_2018_LC_10m.tif
"""

from __future__ import annotations

import os

from botocore.exceptions import ClientError

from . import source
from . import s3

DEFAULT_DATA_ROOT = "data"


def local_path(data_root: str, key: str) -> str:
    """Local filesystem path mirroring an S3 key under `data_root`.

    The shared `AF_ROOT_PREFIX` is stripped so paths stay short and start at
    the tile id.
    """
    rel = key[len(source.AF_ROOT_PREFIX):] if key.startswith(source.AF_ROOT_PREFIX) else key
    return os.path.join(data_root, *rel.split("/"))


def _remote_size(client, key: str):
    """Return the S3 object size in bytes, or None if it does not exist."""
    try:
        resp = client.head_object(Bucket=source.S3_BUCKET, Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in ("404", "NoSuchKey", "NotFound"):
            return None
        raise
    return resp["ContentLength"]


def download_object(client, key: str, data_root: str = DEFAULT_DATA_ROOT) -> str:
    """Download a single S3 object into the mirrored local tree.

    Returns one of "skipped" (already present and complete), "downloaded",
    or "missing" (the object does not exist remotely).

    A local file whose size already matches the remote `ContentLength` is
    left untouched. Otherwise the object is fetched to a sibling `.part`
    file and atomically renamed into place.
    """
    dest = local_path(data_root, key)
    remote_size = _remote_size(client, key)
    if remote_size is None:
        return "missing"

    if os.path.exists(dest) and os.path.getsize(dest) == remote_size:
        return "skipped"

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    client.download_file(source.S3_BUCKET, key, part)
    os.replace(part, dest)
    return "downloaded"


def download_chip(
    client,
    tile: str,
    chip: str,
    data_root: str = DEFAULT_DATA_ROOT,
    bands=None,
    verbose: bool = True,
) -> dict:
    """Download one chip's full annual time series + its label raster.

    Iterates the chip's per-date Sentinel-2 `source` folders, fetching only
    the requested bands (default: the 6 in `source.DOWNLOAD_BANDS`) that are
    actually present on each date, then the chip label raster.

    Returns a counts dict: downloaded / skipped / missing.
    """
    if bands is None:
        bands = source.DOWNLOAD_BANDS

    counts = {"downloaded": 0, "skipped": 0, "missing": 0}

    dates = s3.list_dates(client, tile, chip)
    if verbose:
        print(f"[{tile}/{chip}] {len(dates)} dates")

    for date in dates:
        assets = s3.list_date_assets(client, tile, chip, date)
        for band in bands:
            key = assets.get(band)
            if key is None:
                # band not present on this date; count it and move on
                counts["missing"] += 1
                if verbose:
                    print(f"  ! {tile}/{chip}/{date} missing band {band}")
                continue
            counts[download_object(client, key, data_root)] += 1

    # chip-level annual label raster
    counts[download_object(client, source.label_key(tile, chip), data_root)] += 1

    if verbose:
        print(f"[{tile}/{chip}] downloaded={counts['downloaded']} "
              f"skipped={counts['skipped']} missing={counts['missing']}")
    return counts


def download_tile(
    client,
    tile: str,
    data_root: str = DEFAULT_DATA_ROOT,
    bands=None,
    chip_limit=None,
    verbose: bool = True,
) -> dict:
    """Download every chip in one MGRS tile (or the first `chip_limit`)."""
    chips = s3.list_chips(client, tile)
    if chip_limit is not None:
        chips = chips[:chip_limit]
    if verbose:
        print(f"== tile {tile}: {len(chips)} chips ==")

    counts = {"downloaded": 0, "skipped": 0, "missing": 0}
    for chip in chips:
        c = download_chip(client, tile, chip, data_root, bands, verbose)
        for k in counts:
            counts[k] += c[k]
    return counts


def download_all(
    data_root: str = DEFAULT_DATA_ROOT,
    bands=None,
    tile_limit=None,
    chip_limit=None,
    verbose: bool = True,
) -> dict:
    """Download the LandCoverNet Africa v1.0 dataset (scoped to `af_v1`).

    `tile_limit` / `chip_limit` cap how many tiles / chips-per-tile are
    pulled, useful for validating the pipeline before a full run. Returns
    aggregate counts.
    """
    client = s3.make_client()
    tiles = s3.list_tiles(client)
    if tile_limit is not None:
        tiles = tiles[:tile_limit]
    if verbose:
        print(f"Downloading {len(tiles)} tile(s) into {data_root}/")

    counts = {"downloaded": 0, "skipped": 0, "missing": 0}
    for tile in tiles:
        c = download_tile(client, tile, data_root, bands, chip_limit, verbose)
        for k in counts:
            counts[k] += c[k]

    if verbose:
        print(f"\nTOTAL downloaded={counts['downloaded']} "
              f"skipped={counts['skipped']} missing={counts['missing']}")
    return counts
