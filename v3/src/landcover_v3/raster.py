"""Tile grid and COG writing, owned by v3 (copied in spirit from v1/v2 so v3 never imports their model code)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import Affine

from landcover.paths import composite_path
from landcover.storage import Ref


@dataclass(frozen=True)
class Grid:
    transform: Affine
    crs: CRS
    shape: tuple[int, int]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        h, w = self.shape
        t = self.transform
        return (t.c, t.f + t.e * h, t.c + t.a * w, t.f)


def tile_grid(tile: str, year: int) -> Grid:
    """Native tile grid, taken from any existing composite of the tile."""
    for month in range(1, 13):
        p = composite_path(tile, year, month)
        if p.exists():
            with p.read() as local, rasterio.open(local) as ds:
                return Grid(ds.transform, ds.crs, ds.shape)
    raise FileNotFoundError(f"no composite for {tile} {year}; build one first (it provides the tile grid)")


def write_cog(ref: Ref, arr: np.ndarray, grid: Grid, names: list[str], dtype: str = "uint8",
              nodata: int | None = None, tags: dict | None = None) -> None:
    arr = arr[None] if arr.ndim == 2 else arr
    with ref.write() as tmp:
        with rasterio.open(tmp, "w", driver="COG", dtype=dtype, count=arr.shape[0], height=grid.shape[0],
                           width=grid.shape[1], crs=grid.crs, transform=grid.transform, nodata=nodata,
                           compress="DEFLATE", blocksize=512, overview_resampling="nearest") as dst:
            dst.write(arr)
            for i, n in enumerate(names, 1):
                dst.set_band_description(i, n)
            if tags:
                dst.update_tags(**tags)


def stored_hash(ref: Ref) -> str | None:
    with ref.read() as p, rasterio.open(p) as ds:
        return ds.tags().get("inputs_hash")


def project(geoms: list, src_crs, dst_crs) -> list:
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def fn(xy):
        x, y = tr.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])

    return list(shapely.transform(np.array(geoms, dtype=object), fn))
