"""Find a saved Sentinel preview or reconstruct one from the job's cached tile composites."""
from __future__ import annotations

import hashlib
import tempfile
import threading
from pathlib import Path

from landcover.aoi import load_grid, parse_aoi
from landcover.imagery import PREVIEW_SUFFIX, write_preview
from landcover.mosaic import mosaic_month
from landcover.paths import composite_path
from landcover.predict import window_months
from landcover.storage import Ref

from . import rasters

_build_lock = threading.Lock()


class ImageryUnavailable(LookupError):
    pass


def input_months(ym: tuple[int, int] | None, model: dict | None) -> list[str]:
    if ym is None:
        return []
    months = sorted(window_months(*ym)) if (model or {}).get("kind") == "yearly" else [ym]
    return [f"{year:04d}{month:02d}" for year, month in months]


def _sibling(cls: Ref, name: str) -> Ref:
    ref = cls.sibling(name)
    if (path := ref.local_path()) is not None and path.resolve().parent != path.parent.resolve():
        raise ImageryUnavailable(f"{name} must be in the class map folder.")
    return ref


def source(cls: Ref, requested: str, anchor: str, job: dict | None) -> tuple[Ref, str]:
    """Return a georeferenced preview (or legacy composite) plus its provenance label."""
    stem = cls.name.removesuffix(cls.suffix)
    if requested == anchor and stem.endswith("_class"):
        stem = stem.removesuffix("_class").removesuffix("_urban")   # the urban greenery cleanup shares the preview
        for suffix, label in ((PREVIEW_SUFFIX, "saved"), (cls.suffix, "legacy")):
            ref = _sibling(cls, f"{stem}{suffix}")
            if ref.exists():
                return ref, label
    if not job or not job.get("tiles"):
        raise ImageryUnavailable("No saved Sentinel imagery or job tile information for this map.")
    aoi_ref = _sibling(cls, "aoi.geojson")
    if not aoi_ref.exists():
        raise ImageryUnavailable("The job polygon is missing; the Sentinel composite cannot be reconstructed.")

    year, month = int(requested[:4]), int(requested[4:])
    tile_names = set(job["tiles"])
    refs = {tile: composite_path(tile, year, month) for tile in sorted(tile_names)}
    try:
        identities = [rasters.identity(aoi_ref), *(rasters.identity(ref) for ref in refs.values())]
    except FileNotFoundError as e:
        raise ImageryUnavailable("Required tile composites are no longer available for this month.") from e
    inputs = hashlib.sha256("|".join(identities).encode()).hexdigest()[:24]
    out = rasters.derived_file(cls, f".sentinel-v1.{requested}.{inputs}.tif")
    if not out.exists():
        # A reconstruction can require a full AOI mosaic. Do not run several at once.
        with _build_lock:
            if not out.exists():
                aoi = parse_aoi(aoi_ref.read_json()).geometry
                tiles = [tile for tile in load_grid() if tile.name in tile_names]
                if len(tiles) != len(tile_names):
                    raise ImageryUnavailable("The job refers to tiles absent from the current grid.")
                with tempfile.TemporaryDirectory(dir=out.parent) as temp:
                    mosaic = mosaic_month(aoi, tiles, year, month, Path(temp) / "input.tif",
                                          composite_for=lambda tile, _year, _month: refs[tile])
                    if mosaic.missing_tiles:
                        raise ImageryUnavailable("Required tile composites disappeared during reconstruction.")
                    write_preview(mosaic.image, out)
    return rasters.locate(out), "reconstructed"
