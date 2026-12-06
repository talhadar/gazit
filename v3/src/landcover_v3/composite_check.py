"""Check that the composites of the training window exist and are valid."""
from __future__ import annotations

from dataclasses import dataclass, field

import rasterio

from .composite_io import BAND_NAMES, WATER_BAND_NAMES
from .config import Config
from .paths import composite_path, composite_stats_path, composite_water_path

TileMonth = tuple[str, int, int]


@dataclass
class CheckResult:
    required: list[TileMonth]
    missing: list[TileMonth] = field(default_factory=list)
    invalid: list[tuple[str, int, int, str]] = field(default_factory=list)  # (tile, year, month, reason)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.invalid


def invalid_reason(tile: str, year: int, month: int) -> str | None:
    """Why an existing composite is unusable, or None when it is valid.

    Valid: a stats sidecar and a water-share sidecar next to it and (when the file is on local storage) a 7-band int16 raster whose
    bands are named like the written ones. A composite on object storage is not downloaded to be inspected:
    there only existence, a non-zero size and the stats sidecar are checked."""
    tif = composite_path(tile, year, month)
    if not composite_stats_path(tile, year, month).exists():
        return "stats sidecar missing"
    water = composite_water_path(tile, year, month)
    if not water.exists():
        return "water sidecar missing (rebuild the tile-month to backfill)"
    winfo = water.stat()
    if winfo is None or winfo.size == 0:
        return "empty water sidecar"
    info = tif.stat()
    if info is None or info.size == 0:
        return "empty file"
    local = tif.local_path()
    if local is None:
        return None
    try:
        with rasterio.open(local) as ds:
            grid = (ds.shape, ds.transform, ds.crs)
            if ds.count != len(BAND_NAMES) or any(d != "int16" for d in ds.dtypes):
                return f"expected {len(BAND_NAMES)} int16 bands, found {ds.count} ({ds.dtypes[0]})"
            if list(ds.descriptions) != BAND_NAMES:
                return f"unexpected band names {list(ds.descriptions)}"
        if (wlocal := water.local_path()) is not None:
            with rasterio.open(wlocal) as ds:
                if ds.count != len(WATER_BAND_NAMES) or any(d != "float32" for d in ds.dtypes):
                    return f"water sidecar: expected {len(WATER_BAND_NAMES)} float32 bands, found {ds.count} ({ds.dtypes[0]})"
                if list(ds.descriptions) != WATER_BAND_NAMES:
                    return f"water sidecar: unexpected band names {list(ds.descriptions)}"
                if (ds.shape, ds.transform, ds.crs) != grid:
                    return "water sidecar: grid differs from the composite"
    except rasterio.errors.RasterioError as e:
        return f"unreadable: {e}"
    return None


def check_composites(cfg: Config, tiles: list[str] | None = None,
                     months: list[tuple[int, int]] | None = None) -> CheckResult:
    required = cfg.tile_months(tiles, months)
    res = CheckResult(required)
    for tile, y, m in required:
        if not composite_path(tile, y, m).exists():
            res.missing.append((tile, y, m))
        elif (why := invalid_reason(tile, y, m)) is not None:
            res.invalid.append((tile, y, m, why))
    return res


def report(res: CheckResult) -> str:
    n = len(res.required)
    good = n - len(res.missing) - len(res.invalid)
    lines = [f"{good}/{n} composites present and valid"]
    lines += [f"  missing {t} {y}-{m:02d}" for t, y, m in res.missing]
    lines += [f"  invalid {t} {y}-{m:02d}: {why}" for t, y, m, why in res.invalid]
    return "\n".join(lines)
