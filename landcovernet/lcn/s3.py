"""Unsigned/public S3 access + prefix-traversal enumeration for source.coop.

There is no STAC catalog, so chips/dates/assets are enumerated by walking
S3 prefixes with a shared unsigned client.
"""

from __future__ import annotations

import boto3
from botocore import UNSIGNED
from botocore.client import Config

from . import source


def make_client():
    """Return a boto3 S3 client for source.coop with unsigned/public reads."""
    return boto3.client(
        "s3",
        endpoint_url=source.S3_ENDPOINT,
        config=Config(signature_version=UNSIGNED),
    )


def _list_common_prefixes(client, prefix: str):
    """Yield the immediate 'subdirectory' names directly under `prefix`."""
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=source.S3_BUCKET, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            full = cp["Prefix"]
            yield full[len(prefix):].rstrip("/")


def list_tiles(client):
    """List all MGRS tile ids in LandCoverNet Africa v1.0."""
    return sorted(_list_common_prefixes(client, source.AF_ROOT_PREFIX))


def list_chips(client, tile: str):
    """List chip indices (e.g. '00') for one tile. Skips S1/S2/L8 if any leak."""
    names = _list_common_prefixes(client, source.tile_prefix(tile))
    return sorted(n for n in names if n.isdigit())


def list_dates(client, tile: str, chip: str):
    """List Sentinel-2 acquisition dates (YYYYMMDD) for one chip, in order."""
    prefix = source.chip_s2_prefix(tile, chip)
    dates = []
    for name in _list_common_prefixes(client, prefix):
        # folder name is <TILE>_<CHIP>_<YYYYMMDD>
        parts = name.split("_")
        if parts and parts[-1].isdigit() and len(parts[-1]) == 8:
            dates.append(parts[-1])
    return sorted(dates)


def list_date_assets(client, tile: str, chip: str, date: str):
    """List band asset keys present in one date folder (band -> key)."""
    prefix = source.date_prefix(tile, chip, date)
    resp = client.list_objects_v2(Bucket=source.S3_BUCKET, Prefix=prefix)
    assets = {}
    for obj in resp.get("Contents", []):
        name = obj["Key"][len(prefix):]
        # <TILE>_<CHIP>_<DATE>_<BAND>_10m.tif
        stem = name[:-len("_10m.tif")] if name.endswith("_10m.tif") else name
        band = stem.split("_")[-1]
        assets[band] = obj["Key"]
    return assets
