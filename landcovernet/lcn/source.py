"""Confirmed ground truth for the LandCoverNet Africa v1.0 data source.

Verified 2026-08-09 by probing the live source.coop S3 endpoint with
unsigned/public access (see verify_source.py). These constants replace
guessing so every later stage traverses real paths.

Findings
--------
- Access is a plain S3-compatible endpoint, NOT the deprecated Radiant
  MLHub API and NOT a STAC catalog (no catalog/collection/item JSON exists
  anywhere in the tree). Enumeration is by S3 prefix traversal.
- Endpoint: https://data.source.coop  (S3-compatible, unsigned reads).
- Bucket: "radiantearth"; the Africa dataset lives under
  "landcovernet/landcovernet_af/data/v1.0/2018/".
- Layout: <root>/<TILE>/<CHIP>/  where TILE is an MGRS id (e.g. 28QDE) and
  CHIP is a two-digit index (00..). ~66 tiles, 1980 chips total.
- Each chip contains:
    * S2/<TILE>_<CHIP>_<YYYYMMDD>/ ... per-date Sentinel-2 folders (the
      annual time series). Assets are 10m GeoTIFFs already:
      <TILE>_<CHIP>_<YYYYMMDD>_{B01,B02,B03,B04,B05,B06,B07,B08,B8A,
      B09,B11,B12,CLD,SCL}_10m.tif
      NOTE: every band including SCL is pre-resampled to 10m here.
    * S1/  and  L8/  ... Sentinel-1 / Landsat-8 modalities (SKIPPED).
    * Duplicate flat <TILE>_<CHIP>_<YYYYMMDD>/ folders mirror S2/ at the
      chip root; we use the S2/ subfolder to stay unambiguous.
    * <TILE>_<CHIP>_2018_LC_10m.tif ... the 10m annual land-cover label
      raster (uint16, EPSG:326xx, nodata=0, class ids 1..7).
    * <TILE>_<CHIP>_labeling_dates.csv ... the dates a human labeled from.
"""

from __future__ import annotations

# --- endpoint / bucket -------------------------------------------------------
S3_ENDPOINT = "https://data.source.coop"
S3_BUCKET = "radiantearth"

# Root prefix for LandCoverNet Africa v1.0 (2018 is the only/annual year).
AF_ROOT_PREFIX = "landcovernet/landcovernet_af/data/v1.0/2018/"

# Public HTTPS base for the same objects (usable by rasterio /vsicurl).
HTTPS_BASE = f"{S3_ENDPOINT}/{S3_BUCKET}/"

# No STAC catalog exists; enumeration is by S3 prefix traversal.
HAS_STAC_CATALOG = False

# --- band contract -----------------------------------------------------------
# Only these Sentinel-2 assets are used by the pipeline. SCL is used strictly
# as a cloud mask and then discarded (never a model feature).
FEATURE_BANDS = ["B02", "B03", "B04", "B08", "B11"]
MASK_BAND = "SCL"
DOWNLOAD_BANDS = FEATURE_BANDS + [MASK_BAND]  # the 6 rasters we fetch per date

LABEL_SUFFIX = "_2018_LC_10m.tif"  # chip-level annual label raster suffix


# --- path helpers ------------------------------------------------------------
def tile_prefix(tile: str) -> str:
    """S3 prefix for one MGRS tile, e.g. tile_prefix('28QDE')."""
    return f"{AF_ROOT_PREFIX}{tile}/"


def chip_prefix(tile: str, chip: str) -> str:
    """S3 prefix for one chip, e.g. chip_prefix('28QDE', '00')."""
    return f"{tile_prefix(tile)}{chip}/"


def chip_s2_prefix(tile: str, chip: str) -> str:
    """S3 prefix for a chip's Sentinel-2 per-date time series."""
    return f"{chip_prefix(tile, chip)}S2/"


def date_prefix(tile: str, chip: str, date: str) -> str:
    """S3 prefix for one S2 acquisition date folder (date as YYYYMMDD)."""
    return f"{chip_s2_prefix(tile, chip)}{tile}_{chip}_{date}/"


def band_key(tile: str, chip: str, date: str, band: str) -> str:
    """S3 key for a single band GeoTIFF on a given date."""
    return f"{date_prefix(tile, chip, date)}{tile}_{chip}_{date}_{band}_10m.tif"


def label_key(tile: str, chip: str) -> str:
    """S3 key for a chip's 10m annual land-cover label raster."""
    return f"{chip_prefix(tile, chip)}{tile}_{chip}{LABEL_SUFFIX}"


def https_url(key: str) -> str:
    """Public HTTPS URL for an S3 key (for rasterio /vsicurl reads)."""
    return f"{HTTPS_BASE}{key}"
