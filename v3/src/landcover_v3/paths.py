"""v3 artifact locations, all under a ``v3/`` prefix of the shared ``labels`` kind so v1/v2 files are never touched."""
from __future__ import annotations

from landcover.paths import artifact
from landcover.storage import Ref


def labels_dir(tile: str) -> Ref:
    return artifact("labels", f"v3/{tile}")


def label_path(tile: str, year: int) -> Ref:
    """uint8 label raster (2 building, 255 not labelled in the tracer); carries ``inputs_hash``."""
    return labels_dir(tile) / f"{tile}_{year}_label.tif"


def building_fraction_path(tile: str, year: int) -> Ref:
    """float32 building footprint area fraction per pixel."""
    return labels_dir(tile) / f"{tile}_{year}_building_fraction.tif"


def osm_buildings_path(snapshot: str, tile: str, filter_key: str) -> Ref:
    """Cached ohsome answer, per snapshot, tile and tag filter."""
    return artifact("labels", f"v3/osm/{snapshot}/{tile}_{filter_key}/buildings.json")
