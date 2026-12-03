"""v3 artifact locations, all under a ``v3/`` prefix of the shared ``labels`` kind so v1/v2 files are never touched."""
from __future__ import annotations

from landcover.paths import artifact
from landcover.storage import Ref


def labels_dir(tile: str) -> Ref:
    return artifact("labels", f"v3/{tile}")


def label_path(tile: str, year: int, month: int) -> Ref:
    """Per tile-month: uint8, band 1 'label' (training), band 2 'label_score' (scoring); 255 = not trained on.
    Carries ``inputs_hash`` (static label fingerprint + the month's SCL water-share sidecar)."""
    return labels_dir(tile) / f"{tile}_{year}{month:02d}_label.tif"


def building_fraction_path(tile: str, year: int) -> Ref:
    """float32 building footprint area fraction per pixel."""
    return labels_dir(tile) / f"{tile}_{year}_building_fraction.tif"


def osm_cache_path(snapshot: str, tile: str, filter_key: str, name: str) -> Ref:
    """Cached ohsome answer (``name``: buildings, roads, rail, areas), per snapshot, tile and tag filter."""
    return artifact("labels", f"v3/osm/{snapshot}/{tile}_{filter_key}/{name}.json")


def osm_buildings_path(snapshot: str, tile: str, filter_key: str) -> Ref:
    return osm_cache_path(snapshot, tile, filter_key, "buildings")


def other_human_made_fraction_path(tile: str, year: int) -> Ref:
    """float32 share of each pixel covered by buffered roads, rail and infrastructure polygons."""
    return labels_dir(tile) / f"{tile}_{year}_other_human_made_fraction.tif"


def agricultural_fraction_path(tile: str, year: int) -> Ref:
    """float32 share of each pixel covered by farmland-type landuse polygons (before the overlap order is applied)."""
    return labels_dir(tile) / f"{tile}_{year}_agricultural_fraction.tif"


def osm_water_fraction_path(tile: str, year: int) -> Ref:
    """float32 share of each pixel that is OSM water: inland water polygons or sea (outside the land polygons)."""
    return labels_dir(tile) / f"{tile}_{year}_osm_water_fraction.tif"


def water_share_path(tile: str, year: int, month: int) -> Ref:
    """float32 share of valid observations SCL classes as water (NaN: no valid observation), 10 m, next to the
    composite ``<tile>/<tile>_YYYYMM.tif`` whose band layout it leaves untouched. Carries ``inputs_hash``."""
    return artifact("composites", f"{tile}/{tile}_{year}{month:02d}_water_share.tif")


def other_check_path(tile: str, year: int) -> Ref:
    """uint8, 2 bands (worldcover_check, esri_check): 1 where that 2021 map says cropland or built-up (removed from ``other``)."""
    return labels_dir(tile) / f"{tile}_{year}_other_check.tif"


def report_dir() -> Ref:
    return artifact("labels", "v3/report")


def report_json_path() -> Ref:
    return report_dir() / "coverage.json"


def report_md_path() -> Ref:
    return report_dir() / "coverage.md"


def report_preview_path(tile: str, year: int, month: int, col: int, row: int, size: int) -> Ref:
    return report_dir() / "previews" / f"{tile}_{year}{month:02d}_c{col}_r{row}_s{size}.png"
