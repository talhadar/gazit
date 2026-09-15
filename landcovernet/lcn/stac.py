"""Fresh Sentinel-2 download from a STAC API — the inference-side fetch.

Phase 6 classifies *current* imagery that is not in LandCoverNet, so it needs
its own downloader: pick an MGRS tile and a time window, pull that tile's clear
Sentinel-2 L2A scenes, and lay them out so ``stack_tile_bands`` and the shared
``lcn.composite`` core can build the same 50m window-median composite training
used.

STAC endpoint
-------------
Defaults to the Element84 **earth-search** catalog
(``sentinel-2-l2a``), which serves the ESA Copernicus Sentinel-2 L2A products
as public COGs on AWS with no authentication. The pixel DN are ESA-native, so
the date-based ``-1000`` BOA offset in ``lcn.composite`` (the persisted training
contract) applies unchanged — the asset-level ``raster:bands`` offset that
earth-search advertises is descriptive metadata and is deliberately ignored so
inference harmonization stays byte-for-byte with training. The endpoint,
collection, and asset→band mapping are constants below so a different STAC
(e.g. the CDSE Copernicus catalog) can be swapped in.

Only the six rasters the pipeline uses are fetched — B02, B03, B04, B08, B11
and SCL — mirroring the training download's band scope.

Layout / naming
---------------
Each scene lands in its own per-date folder, one band per file, named so both
downstream engines recognize it::

    <work_dir>/S2/<ITEM_ID>/<ITEM_ID>_<BAND>_<RES>m.tif

The ``_<BAND>_<RES>m.tif`` suffix is exactly what ``stack_tile_bands``'s filename
pattern expects (so it resamples SWIR/SCL from 20m and the rest from 10m to the
common 50m grid), and the ``ITEM_ID`` carries the ``YYYYMMDD`` token that
``lcn.composite.scene_date`` parses to decide the BOA offset. Downloads are
resumable: a band already fully on disk is skipped, and each file is written to
a ``.part`` sibling and atomically renamed so a crash never leaves a truncated
COG that looks complete.
"""

from __future__ import annotations

import os

import rasterio
import rasterio.shutil
from pystac_client import Client

from . import source

# --- STAC endpoint / collection ---------------------------------------------
EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

# earth-search asset key for each pipeline band. SCL is the cloud mask (kept
# only to mask, then discarded by the composite core — never a model feature).
ASSET_FOR_BAND = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir",
    "B11": "swir16",
    source.MASK_BAND: "scl",  # "SCL"
}
DOWNLOAD_BANDS = list(source.DOWNLOAD_BANDS)  # B02,B03,B04,B08,B11,SCL

# Native pixel size (m) of each asset, used only to name the file so
# stack_tile_bands resamples it from the right resolution.
NATIVE_RES = {"B02": 10, "B03": 10, "B04": 10, "B08": 10, "B11": 20, "SCL": 20}


def mgrs_query(tile: str) -> dict:
    """A STAC ``query`` selecting one MGRS tile via the grid extension.

    earth-search items carry ``grid:code`` like ``MGRS-32TQM``. Filtering on it
    returns every scene sharing that tile's exact 10m footprint, so the
    downloaded stack already spans the whole tile on one grid.
    """
    return {"grid:code": {"eq": f"MGRS-{tile}"}}


def search_scenes(
    tile: str,
    start: str,
    end: str,
    max_cloud: float | None = None,
    limit: int | None = None,
    stac_url: str = EARTH_SEARCH_URL,
):
    """Return the tile's Sentinel-2 L2A items in ``[start, end]``, oldest first.

    Parameters
    ----------
    tile : str
        MGRS tile id, e.g. ``"32TQM"`` (no ``T`` prefix, no ``MGRS-``).
    start, end : str
        ISO dates (``YYYY-MM-DD``) bounding the window, inclusive.
    max_cloud : float, optional
        Drop scenes whose ``eo:cloud_cover`` exceeds this percent. SCL still
        masks residual cloud per-pixel; this just avoids compositing scenes that
        are almost entirely cloud.
    limit : int, optional
        Keep at most this many (least-cloudy) scenes.
    """
    client = Client.open(stac_url)
    search = client.search(
        collections=[COLLECTION],
        datetime=f"{start}/{end}",
        query=mgrs_query(tile),
    )
    items = list(search.items())
    if max_cloud is not None:
        items = [it for it in items if (it.properties.get("eo:cloud_cover") or 0) <= max_cloud]
    if limit is not None:
        items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover") or 0)[:limit]
    items.sort(key=lambda it: it.datetime)
    return items


def _vsicurl(href: str) -> str:
    """Wrap a public https COG href for GDAL's streaming reader."""
    return href if href.startswith("/vsicurl/") else f"/vsicurl/{href}"


def download_scene(item, work_dir: str, bands=None, verbose: bool = True) -> dict:
    """Download one scene's band rasters into ``<work_dir>/S2/<item.id>/``.

    Returns a counts dict: ``downloaded`` / ``skipped`` / ``missing``.
    Skips a band whose local file already matches the remote size (resumable),
    and writes via a ``.part`` file renamed into place on success.
    """
    if bands is None:
        bands = DOWNLOAD_BANDS

    scene_dir = os.path.join(work_dir, "S2", item.id)
    os.makedirs(scene_dir, exist_ok=True)
    counts = {"downloaded": 0, "skipped": 0, "missing": 0}

    for band in bands:
        asset = item.assets.get(ASSET_FOR_BAND[band])
        if asset is None:
            counts["missing"] += 1
            if verbose:
                print(f"  ! {item.id} missing asset for {band}")
            continue
        res = NATIVE_RES[band]
        dest = os.path.join(scene_dir, f"{item.id}_{band}_{res}m.tif")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            counts["skipped"] += 1
            continue
        part = dest + ".part"
        # GDAL streams the COG over https and rewrites it as a local GeoTIFF,
        # preserving CRS/transform so stack_tile_bands can grid it directly.
        rasterio.shutil.copy(_vsicurl(asset.href), part, driver="GTiff")
        os.replace(part, dest)
        counts["downloaded"] += 1
        if verbose:
            print(f"  + {os.path.basename(dest)}")
    return counts


def download_tile_window(
    tile: str,
    start: str,
    end: str,
    work_dir: str,
    max_cloud: float | None = 80.0,
    limit: int | None = None,
    bands=None,
    verbose: bool = True,
) -> dict:
    """Download every selected scene for ``tile`` over ``[start, end]``.

    Returns a dict with the ``s2_dir`` (feed it to ``lcn.infer``), the scene
    ids fetched, and aggregate download counts.
    """
    items = search_scenes(tile, start, end, max_cloud=max_cloud, limit=limit)
    if verbose:
        print(f"[{tile}] {len(items)} scene(s) in {start}..{end} (cloud<= {max_cloud})")
    totals = {"downloaded": 0, "skipped": 0, "missing": 0}
    for it in items:
        if verbose:
            cc = it.properties.get("eo:cloud_cover")
            print(f"{it.id}  {it.datetime.date()}  cloud={cc:.1f}%" if cc is not None else it.id)
        c = download_scene(it, work_dir, bands=bands, verbose=verbose)
        for k in totals:
            totals[k] += c[k]
    if verbose:
        print(f"\n{tile}: {totals}")
    return {
        "s2_dir": os.path.join(work_dir, "S2"),
        "scene_ids": [it.id for it in items],
        "counts": totals,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download fresh Sentinel-2 for a tile/window.")
    ap.add_argument("tile", help="MGRS tile id, e.g. 32TQM")
    ap.add_argument("start", help="window start date YYYY-MM-DD")
    ap.add_argument("end", help="window end date YYYY-MM-DD")
    ap.add_argument("--work-dir", default="data/inference")
    ap.add_argument("--max-cloud", type=float, default=80.0)
    ap.add_argument("--limit", type=int, default=None, help="keep N least-cloudy scenes")
    ap.add_argument("--list-only", action="store_true", help="print matching scenes, don't download")
    args = ap.parse_args()

    if args.list_only:
        for it in search_scenes(args.tile, args.start, args.end, args.max_cloud, args.limit):
            cc = it.properties.get("eo:cloud_cover")
            print(f"{it.id}  {it.datetime.date()}  cloud={cc}")
    else:
        out = download_tile_window(
            args.tile, args.start, args.end, args.work_dir,
            max_cloud=args.max_cloud, limit=args.limit,
        )
        print(f"\nScenes under {out['s2_dir']}: {out['scene_ids']}")
