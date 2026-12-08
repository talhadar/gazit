"""Render a v3 class map to a Web-Mercator PNG (nearest neighbour, the 5-class colours, nodata transparent)."""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from landcover_v3.storage import Ref

from . import rasters
from .classes import COLOURS, NAMES, NODATA

MAX_PX = 4096
WEB_MERCATOR = "EPSG:3857"
EARTH_R = 6378137.0

_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


class RenderError(ValueError):
    pass


def _lock_for(key: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(key, threading.Lock())


def _to_lonlat(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / EARTH_R), math.degrees(2 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2)


def _target_grid(src, max_px: int) -> tuple[Affine, int, int]:
    tr, w, h = calculate_default_transform(src.crs, WEB_MERCATOR, src.width, src.height, *src.bounds)
    long_side = max(w, h)
    if long_side > max_px:
        f = long_side / max_px
        nw, nh = max(1, math.ceil(w / f)), max(1, math.ceil(h / f))
        tr, w, h = tr @ Affine.scale(w / nw, h / nh), nw, nh
    return tr, w, h


def bounds_latlng(path: Path, max_px: int = MAX_PX) -> list[list[float]]:
    """``[[south, west], [north, east]]`` of the rendered PNG."""
    with rasterio.open(path) as src:
        tr, w, h = _target_grid(src, max_px)
    west, north = _to_lonlat(tr.c, tr.f)
    east, south = _to_lonlat(tr.c + tr.a * w, tr.f + tr.e * h)
    return [[south, west], [north, east]]


def _lut(hidden: frozenset[int]) -> np.ndarray:
    lut = np.zeros((256, 4), dtype=np.uint8)
    for code, rgb in COLOURS.items():
        if code not in hidden:
            lut[code] = (*rgb, 255)
    return lut


def _render(path: Path, hidden: frozenset[int], max_px: int) -> np.ndarray:
    with rasterio.open(path) as src:
        if src.count != 1 or src.dtypes[0] != "uint8":
            raise RenderError(f"{path.name} is not a single-band 8-bit class map")
        grid = _target_grid(src, max_px)
        f = max(1.0, max(src.width, src.height) / (2 * max_px))
        h, w = max(1, round(src.height / f)), max(1, round(src.width / f))
        data = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        tr, crs = src.transform @ Affine.scale(src.width / w, src.height / h), src.crs
    tgt, tw, th = grid
    out = np.full((th, tw), NODATA, np.uint8)
    reproject(data, out, src_transform=tr, src_crs=crs, dst_transform=tgt, dst_crs=WEB_MERCATOR,
              resampling=Resampling.nearest, src_nodata=NODATA, dst_nodata=NODATA)
    return _lut(hidden)[out]


def render_png(ref: Ref, hidden: frozenset[int] | set[int] = frozenset(), *, max_px: int = MAX_PX) -> Path:
    """The class map as an RGBA PNG in the cache area, keyed by the source's identity."""
    hidden = frozenset(hidden)
    tag = ("." + "h" + "-".join(map(str, sorted(hidden)))) if hidden else ""
    try:
        png = rasters.derived_file(ref, f".render.v3{tag}.{max_px}px.png")
    except FileNotFoundError:
        raise RenderError(f"{ref.name} does not exist")
    with _lock_for(str(png)):
        if png.exists():
            return png
        with ref.read() as local:
            rgba = _render(local, hidden, max_px)
        tmp = png.with_name(png.name + ".tmp")
        Image.fromarray(rgba, "RGBA").save(tmp, format="PNG", compress_level=3)
        os.replace(tmp, png)
    return png


def parse_hidden(text: str | None) -> frozenset[int]:
    if not text:
        return frozenset()
    try:
        codes = {int(p) for p in text.split(",") if p.strip()}
    except ValueError:
        raise RenderError("hide must be a comma-separated list of class codes")
    if any(c not in NAMES for c in codes):
        raise RenderError(f"class codes are {sorted(NAMES)}")
    return frozenset(codes)


def inspect(path: Path, lat: float, lng: float) -> dict:
    """Class under (lat, lng): ``{"inside": bool, "class": {code, name} | None}``."""
    from rasterio.warp import transform
    if not (math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180):
        raise RenderError("lat/lng out of range")
    with rasterio.open(path) as src:
        xs, ys = transform("EPSG:4326", src.crs, [lng], [lat])
        row, col = src.index(xs[0], ys[0])
        if not (0 <= row < src.height and 0 <= col < src.width):
            return {"inside": False, "class": None}
        code = int(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
    return {"inside": True, "class": None if code not in NAMES else {"code": code, "name": NAMES[code]}}
