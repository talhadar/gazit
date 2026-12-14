"""Server-side rendering of class maps into Web-Mercator PNGs for the map viewer.

The browser only places the PNG (an image overlay) and changes its opacity, so everything that decides
what a pixel looks like happens here:

* classes: nearest-neighbour warp, colours from the raster's own colour table, nodata and hidden classes
  transparent;
* capped at about ``MAX_PX`` on the long side, and cached in the cache area keyed by the source's identity.

Sentinel previews use the class map's display grid, with transparent pixels where imagery is missing.
"""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from landcover.imagery import PREVIEW_NAMES, RGB_BANDS, natural_colour
from landcover.storage import Ref

from . import rasters

MAX_PX = 4096
WEB_MERCATOR = "EPSG:3857"
CLASS_NODATA = 255
# Default exclusions for existing non-yearly models.
EXCLUDED_CODES = frozenset({2})
QUALITY_BAND = 7              # 1-based: five reflectance bands, acquisition day, quality
QUALITY_NODATA = 2
EARTH_R = 6378137.0

# Used only when a class map carries no colour table of its own.
FALLBACK_PALETTE = [(65, 105, 225), (124, 188, 70), (200, 70, 60), (190, 175, 130), (150, 20, 20),
                    (240, 140, 60), (120, 80, 160), (60, 170, 170)]

KINDS = ("class",)

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class RenderError(ValueError):
    pass


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _to_lonlat(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / EARTH_R), math.degrees(2 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2)


def _target_grid(src: rasterio.DatasetReader, max_px: int) -> tuple[Affine, int, int]:
    """The Web-Mercator grid for ``src``, shrunk (never enlarged) so the long side is at most ``max_px``."""
    tr, w, h = calculate_default_transform(src.crs, WEB_MERCATOR, src.width, src.height, *src.bounds)
    long_side = max(w, h)
    if long_side > max_px:
        f = long_side / max_px
        nw, nh = max(1, math.ceil(w / f)), max(1, math.ceil(h / f))
        tr, w, h = tr @ Affine.scale(w / nw, h / nh), nw, nh
    return tr, w, h


def bounds_latlng(path: Path, max_px: int = MAX_PX) -> list[list[float]]:
    """``[[south, west], [north, east]]`` of the rendered PNG -- header read only."""
    with rasterio.open(path) as src:
        tr, w, h = _target_grid(src, max_px)
    west, north = _to_lonlat(tr.c, tr.f)
    east, south = _to_lonlat(tr.c + tr.a * w, tr.f + tr.e * h)
    return [[south, west], [north, east]]


def _read_decimated(src: rasterio.DatasetReader, indexes, max_px: int, resampling: Resampling):
    """Read ``indexes`` no larger than about twice the output cap, so a huge area never fills memory."""
    f = max(1.0, max(src.width, src.height) / (2 * max_px))
    h, w = max(1, round(src.height / f)), max(1, round(src.width / f))
    shape = (len(indexes), h, w) if isinstance(indexes, list) else (h, w)
    data = src.read(indexes, out_shape=shape, resampling=resampling)
    return data, src.transform @ Affine.scale(src.width / w, src.height / h)


def _warp(arr: np.ndarray, src_tr: Affine, src_crs, grid: tuple[Affine, int, int], resampling: Resampling,
          fill: float, dtype, nodata: float | None = None) -> np.ndarray:
    tr, w, h = grid
    bands = arr if arr.ndim == 3 else arr[None]
    out = np.full((bands.shape[0], h, w), fill, dtype=dtype)
    reproject(bands, out, src_transform=src_tr, src_crs=src_crs, dst_transform=tr, dst_crs=WEB_MERCATOR,
              resampling=resampling, src_nodata=nodata, dst_nodata=fill if nodata is not None else None)
    return out if arr.ndim == 3 else out[0]


def colour_table(path: Path) -> dict[int, tuple[int, int, int]]:
    """Class code -> RGB from the raster's own colour table (never hard-coded here)."""
    with rasterio.open(path) as src:
        try:
            cm = src.colormap(1)
        except ValueError:
            cm = {}
    return {int(k): tuple(int(c) for c in v[:3]) for k, v in cm.items() if int(k) != CLASS_NODATA}


def _lut(table: dict[int, tuple[int, int, int]], hidden: frozenset[int]) -> np.ndarray:
    lut = np.zeros((256, 4), dtype=np.uint8)
    for code, rgb in table.items():
        if 0 <= code < 255 and code not in hidden:
            lut[code] = (*rgb, 255)
    return lut


def _render_class(path: Path, hidden: frozenset[int], max_px: int) -> tuple[np.ndarray, Affine, int, int]:
    with rasterio.open(path) as src:
        grid = _target_grid(src, max_px)
        nodata = int(src.nodata) if src.nodata is not None else CLASS_NODATA
        data, tr = _read_decimated(src, 1, max_px, Resampling.nearest)
        crs = src.crs
    table = colour_table(path)
    if not table:                      # a bare class map: give every code present a stable colour
        table = {int(c): FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)]
                 for i, c in enumerate(np.unique(data)) if int(c) != nodata}
    warped = _warp(data, tr, crs, grid, Resampling.nearest, nodata, data.dtype, nodata=nodata)
    codes = np.where(warped == nodata, CLASS_NODATA, warped).astype(np.uint8)
    return _lut(table, hidden)[codes], *grid


def _png_suffix(kind: str, hidden: frozenset[int], max_px: int) -> str:
    tag = "" if not hidden else ".h" + "-".join(str(c) for c in sorted(hidden))
    cap = "" if max_px == MAX_PX else f".{max_px}px"
    return f".render.{kind}{tag}{cap}.png"


def render_png(src: "Ref | Path | str", kind: str, hidden: frozenset[int] | set[int] = frozenset(), *,
               max_px: int = MAX_PX, excluded: frozenset[int] = EXCLUDED_CODES) -> Path:
    """Render the class map ``src`` (a path, URI or Ref) to a PNG in the cache area and return its path.

    The PNG is keyed by the source's identity (URI + ETag/size), so a rewritten source is re-rendered and
    nothing is written beside the source or into a results folder.
    """
    if kind not in KINDS:
        raise RenderError(f"cannot render {kind!r}: only class maps are shown")
    ref = rasters.locate(src)
    hidden = frozenset(hidden) | excluded
    try:
        png = rasters.derived_file(ref, _png_suffix(kind, hidden, max_px))
    except FileNotFoundError:
        raise RenderError(f"{ref.name} does not exist")
    with _lock_for(str(png)):
        if png.exists():
            return png
        with ref.read() as local:
            rgba, *_ = _render_class(local, hidden, max_px)
        tmp = png.with_name(png.name + ".tmp")
        Image.fromarray(rgba, "RGBA").save(tmp, format="PNG", compress_level=3)
        os.replace(tmp, png)
    return png


def sentinel_png(source: Ref, cls: Ref) -> Path:
    """Render a compact preview or legacy composite onto the class map's exact display grid."""
    png = rasters.derived_file(source, f".sentinel-v1.{rasters.identity(cls)}.png")
    with _lock_for(str(png)):
        if png.exists():
            return png
        with cls.read() as local, rasterio.open(local) as reference:
            grid = _target_grid(reference, MAX_PX)
            bounds, crs = reference.bounds, reference.crs
        with source.read() as local, rasterio.open(local) as src:
            if src.crs != crs or not np.allclose(src.bounds, bounds, atol=1e-5, rtol=0):
                raise RenderError("Sentinel imagery does not align with the class map.")
            if src.descriptions == PREVIEW_NAMES:
                data, tr = _read_decimated(src, [1, 2, 3, 5], MAX_PX, Resampling.nearest)
                rgb = data[:3]
            elif src.count == QUALITY_BAND:
                data, tr = _read_decimated(src, [*RGB_BANDS, QUALITY_BAND], MAX_PX, Resampling.nearest)
                rgb = natural_colour(data[:3])
            else:
                raise RenderError("The saved imagery is not a Sentinel-2 composite or preview.")
        alpha = (data[-1] != QUALITY_NODATA).astype(np.uint8) * 255
        rgba = _warp(np.concatenate((rgb, alpha[None])), tr, crs, grid, Resampling.nearest, 0, np.uint8)
        tmp = png.with_name(png.name + ".tmp")
        Image.fromarray(np.moveaxis(rgba, 0, -1), "RGBA").save(tmp, format="PNG", compress_level=3)
        os.replace(tmp, png)
    return png


def excluded_codes(model: dict | None) -> frozenset[int]:
    return frozenset() if (model or {}).get("kind") == "yearly" else EXCLUDED_CODES


def legend(model: dict | None, class_map: "Ref | Path | None", refine_codes: dict | None = None) -> list[dict]:
    """Legend rows ``{code, name, color, refined}`` from the run's class list (and the stage-2 output codes
    when the job was refined); colours come from the class map's colour table."""
    names = {int(k): str(v) for k, v in ((model or {}).get("classes") or {}).items()}
    refined = {int(v): str(k) for k, v in (refine_codes or {}).items()}
    names.update(refined)
    table = {}
    if class_map is not None:
        ref = rasters.locate(class_map)
        if ref.exists():
            with ref.read() as local:
                table = colour_table(local)
    rows = []
    for i, code in enumerate(sorted(c for c in names if c not in excluded_codes(model))):
        rgb = table.get(code) or FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)]
        rows.append({"code": code, "name": names[code], "color": list(rgb), "refined": code in refined})
    return rows


def parse_hidden(text: str | None) -> frozenset[int]:
    if not text:
        return frozenset()
    try:
        codes = {int(p) for p in text.split(",") if p.strip() != ""}
    except ValueError:
        raise RenderError("hide must be a comma-separated list of class codes")
    if any(not 0 <= c < 255 for c in codes):
        raise RenderError("class codes are 0 to 254")
    return frozenset(codes)


def month_files(folder: Ref, month: dict) -> dict[str, Ref]:
    """Output files recorded for a finished month, as refs guaranteed to sit directly in the job folder."""
    out = {}
    outputs = month.get("outputs") or {}

    def pick(*keys):
        for key in keys:
            name = outputs.get(key)
            if name and Path(name).name == name and (folder / name).exists():
                return folder / name
        return None

    if (p := pick("class_map")) is not None:
        out["class"] = p
    # only the pixel popup reads this: the slim quality raster, or the 7-band image of older jobs
    if (p := pick("quality", "image")) is not None:
        out["image"] = p
    return out


def refinement_codes(model: dict | None) -> dict:
    """Output codes of the stage-2 run a refined job used (read from its manifest), or ``{}``."""
    run = (model or {}).get("refine_run")
    if not run:
        return {}
    try:
        from landcover.runs import resolve_run
        return (resolve_run(run) / "manifest.json").read_json().get("output_codes") or {}
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------------------------------- pixel inspection
SLIM_BANDS = (1, 2)          # 1-based (day, quality) in the 2-band quality raster
DAY_BAND = 6                  # 1-based: acquisition day of month
QUALITY_LABELS = {0: "clean", 1: "fallback", 2: "no data"}


def _sample(path: Path, lon: float, lat: float) -> dict | None:
    """Band values of the pixel under (lon, lat) and that pixel's outline in lon/lat; ``None`` if off the raster."""
    from rasterio.warp import transform
    from rasterio.windows import Window
    with rasterio.open(path) as src:
        xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
        row, col = src.index(xs[0], ys[0])
        if not (0 <= row < src.height and 0 <= col < src.width):
            return None
        values = src.read(window=Window(col, row, 1, 1))[:, 0, 0]
        tr = src.transform
        ring = [tr @ (col + dx, row + dy) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        cx, cy = zip(*ring)
        lons, lats = transform(src.crs, "EPSG:4326", list(cx), list(cy))
        return {"values": values, "nodata": src.nodata, "outline": [[la, lo] for la, lo in zip(lats, lons)],
                "row": int(row), "col": int(col)}


def inspect(class_map: Path | None, image: Path | None, lat: float, lng: float, names: dict[int, str],
            year: int | None = None, month: int | None = None,
            excluded: frozenset[int] = EXCLUDED_CODES) -> dict:
    """What a click at (lat, lng) hits: class name and code from the class map, quality and acquisition day
    from the image. Each file is sampled on its own grid, so a pair that drifted apart would still be honest."""
    if not (math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180):
        raise RenderError("lat/lng out of range")
    out: dict = {"inside": False, "class": None, "quality": None, "day": None, "date": None,
                 "outline": None, "pixel": None}
    if class_map is not None:
        s = _sample(class_map, lng, lat)
        if s is not None:
            out["inside"] = True
            out["outline"], out["pixel"] = s["outline"], [s["row"], s["col"]]
            code = int(s["values"][0])
            nodata = int(s["nodata"]) if s["nodata"] is not None else CLASS_NODATA
            if code != nodata and code != CLASS_NODATA and code not in excluded:
                out["class"] = {"code": code, "name": names.get(code)}
    if image is not None:
        s = _sample(image, lng, lat)
        if s is not None:
            out["inside"] = True
            if out["outline"] is None:
                out["outline"], out["pixel"] = s["outline"], [s["row"], s["col"]]
            vals = s["values"]
            if len(vals) == len(SLIM_BANDS):          # slim quality raster: (day, quality)
                day, q = int(vals[SLIM_BANDS[0] - 1]), int(vals[SLIM_BANDS[1] - 1])
            elif len(vals) == len(PREVIEW_NAMES):      # compact RGB, day, quality
                day, q = int(vals[3]), int(vals[4])
            elif len(vals) == QUALITY_BAND:            # legacy 7-band image
                q, day = int(vals[QUALITY_BAND - 1]), int(vals[DAY_BAND - 1])
            else:
                raise RenderError("Unsupported raster for acquisition day and quality.")
            out["quality"] = {"value": q, "label": QUALITY_LABELS.get(q, f"unknown ({q})")}
            if q != QUALITY_NODATA and day > 0:
                out["day"] = day
                if year and month:
                    try:
                        out["date"] = f"{year:04d}-{month:02d}-{day:02d}"
                        datetime.strptime(out["date"], "%Y-%m-%d")
                    except ValueError:
                        out["date"] = None
    return out


MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def present_codes(path: Path) -> set[int]:
    """Class codes that actually occur in a class map (read decimated: a legend needs no exact count)."""
    with rasterio.open(path) as src:
        nodata = int(src.nodata) if src.nodata is not None else CLASS_NODATA
        data, _ = _read_decimated(src, 1, MAX_PX, Resampling.nearest)
    return {int(c) for c in np.unique(data)} - {nodata, CLASS_NODATA}
