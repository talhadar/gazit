"""Class-map analysis: pixel counts per class. No knowledge of the web layer.

Rasters are read in row strips of a fixed pixel budget, so memory stays flat however large the map is.
Nodata is 255; every other pixel is "classified".
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import rasterio.errors
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window, transform as window_transform
from shapely.geometry.base import BaseGeometry

from landcover.storage import Ref

from . import rasters

NODATA = 255
BLOCK_PIXELS = 1 << 22        # ~4 M pixels (4 MB as uint8) per read


class ClassMapError(ValueError):
    """The file could not be read as a class map."""


class PolygonTooSmallError(ClassMapError):
    """The polygon contains no pixel centre of the raster grid."""

    def __init__(self):
        super().__init__("polygon is smaller than a map pixel")


def _strips(width: int, height: int, block_pixels: int):
    rows = max(1, block_pixels // max(1, width))
    for top in range(0, height, rows):
        yield Window(0, top, width, min(rows, height - top))


def _nodata_codes(src) -> set[int]:
    nodata = {NODATA}
    if src.nodata is not None and float(src.nodata).is_integer() and 0 <= src.nodata <= 255:
        nodata.add(int(src.nodata))
    return nodata


def count_classes(path: Path, *, block_pixels: int = BLOCK_PIXELS) -> dict:
    """Pixels per class code in a class map.

    Returns ``{"counts": {code: pixels}, "nodata": n, "total": classified}``; ``counts`` holds only codes that
    occur, sorted by code. ``total`` is the sum of ``counts`` (nodata is not part of it).
    """
    try:
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ClassMapError(f"{Path(path).name} is not a single-band class map")
            nodata = _nodata_codes(src)
            hist = np.zeros(256, np.int64)
            for win in _strips(src.width, src.height, block_pixels):
                block = src.read(1, window=win)
                if block.dtype != np.uint8:
                    raise ClassMapError(f"{Path(path).name} is not an 8-bit class map")
                hist += np.bincount(block.ravel(), minlength=256)
    except ClassMapError:
        raise
    except (rasterio.errors.RasterioError, OSError, ValueError) as e:
        raise ClassMapError(f"could not read {Path(path).name}: {e}") from e
    nd = int(sum(hist[c] for c in nodata))
    counts = {c: int(hist[c]) for c in range(256) if c not in nodata and hist[c]}
    return {"counts": counts, "nodata": nd, "total": int(sum(counts.values()))}


def _to_raster_crs(src, geometry: BaseGeometry) -> BaseGeometry:
    """A WGS84 (lon/lat) geometry in the CRS of the open raster ``src``."""
    fwd = pyproj.Transformer.from_crs(4326, src.crs, always_xy=True).transform
    return shapely.transform(geometry, lambda xy: np.column_stack(fwd(xy[:, 0], xy[:, 1])))


def _pixel_window(src, geom: BaseGeometry) -> tuple[int, int, int, int]:
    """Smallest block ``(col0, row0, col1, row1)`` of the raster grid, extended past the raster edges if need be,
    whose pixels include every pixel centre inside ``geom`` (a geometry in the raster's CRS)."""
    inv = ~src.transform
    x0, y0, x1, y1 = geom.bounds
    corners = [inv @ (x, y) for x in (x0, x1) for y in (y0, y1)]
    cols, rows = [c[0] for c in corners], [c[1] for c in corners]
    eps = 1e-6      # float noise from reprojection must not widen the window by a pixel
    return (int(np.floor(min(cols) + eps)), int(np.floor(min(rows) + eps)),
            int(np.ceil(max(cols) - eps)), int(np.ceil(max(rows) - eps)))


def count_classes_in_polygon(path: Path, geometry: BaseGeometry, *, block_pixels: int = BLOCK_PIXELS) -> dict:
    """Pixels per class code among the pixels whose centre lies inside ``geometry`` (WGS84 lon/lat).

    Only the raster window under the polygon's bounding box is read, in strips of ``block_pixels``.
    Returns ``{"counts", "nodata", "total", "polygon_pixels", "coverage", "pixel_area_m2"}``:
    ``polygon_pixels`` counts every pixel centre of the raster grid inside the polygon, also those off the raster;
    ``nodata`` counts nodata pixels inside the polygon; ``total`` is the sum of ``counts``; ``coverage`` is
    ``total / polygon_pixels``; ``pixel_area_m2`` is read from the raster transform. Raises
    ``PolygonTooSmallError`` when no pixel centre falls inside the polygon.
    """
    try:
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ClassMapError(f"{Path(path).name} is not a single-band class map")
            if src.crs is None:
                raise ClassMapError(f"{Path(path).name} has no coordinate system")
            nodata = _nodata_codes(src)
            geom = _to_raster_crs(src, geometry)
            col0, row0, col1, row1 = _pixel_window(src, geom)
            vw = max(1, col1 - col0)
            hist = np.zeros(256, np.int64)
            polygon_pixels = 0
            rows = max(1, block_pixels // vw)
            for top in range(row0, row1, rows):
                win = Window(col0, top, vw, min(rows, row1 - top))
                inside = rasterize([(geom, 1)], out_shape=(int(win.height), vw), fill=0, dtype="uint8",
                                   transform=window_transform(win, src.transform), all_touched=False).astype(bool)
                polygon_pixels += int(inside.sum())
                on = win.intersection(Window(0, 0, src.width, src.height)) if _overlaps(win, src) else None
                if on is None or not inside.any():
                    continue
                block = src.read(1, window=on)
                if block.dtype != np.uint8:
                    raise ClassMapError(f"{Path(path).name} is not an 8-bit class map")
                r0, c0 = int(on.row_off - win.row_off), int(on.col_off - win.col_off)
                keep = inside[r0:r0 + block.shape[0], c0:c0 + block.shape[1]]
                hist += np.bincount(block[keep], minlength=256)
            pixel_area = abs(src.transform.determinant)
    except ClassMapError:
        raise
    except (rasterio.errors.RasterioError, OSError, ValueError) as e:
        raise ClassMapError(f"could not read {Path(path).name}: {e}") from e
    if polygon_pixels == 0:
        raise PolygonTooSmallError()
    nd = int(sum(hist[c] for c in nodata))
    counts = {c: int(hist[c]) for c in range(256) if c not in nodata and hist[c]}
    total = int(sum(counts.values()))
    return {"counts": counts, "nodata": nd, "total": total, "polygon_pixels": polygon_pixels,
            "coverage": total / polygon_pixels, "pixel_area_m2": float(pixel_area)}


def _overlaps(win: Window, src) -> bool:
    return (win.col_off < src.width and win.col_off + win.width > 0
            and win.row_off < src.height and win.row_off + win.height > 0)


CACHE_VERSION = 2


def _read_cache(cache: Path) -> dict | None:
    """The cached result, or None if missing, corrupt or malformed (never raises)."""
    try:
        d = json.loads(cache.read_text())
        if d["version"] != CACHE_VERSION:
            return None
        counts = {int(k): int(v) for k, v in d["result"]["counts"].items()}
        res = {"counts": dict(sorted(counts.items())), "nodata": int(d["result"]["nodata"]),
               "total": int(d["result"]["total"])}
        return res if res["total"] == sum(counts.values()) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_cache(cache: Path, result: dict) -> None:
    """Best effort: an unwritable cache area just means no cache. Written atomically."""
    tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    try:
        payload = {"version": CACHE_VERSION,
                   "result": {**result, "counts": {str(k): v for k, v in result["counts"].items()}}}
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, cache)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def cache_path(src: "Ref | Path | str") -> Path:
    """The count cache of this version of the source, in the cache area (keyed by source identity)."""
    return rasters.derived_file(rasters.locate(src), ".counts.json")


def cached_count_classes(src: "Ref | Path | str", *, block_pixels: int = BLOCK_PIXELS) -> dict:
    """``count_classes`` with a cache in the cache area, keyed by the source's identity (URI, ETag/size).

    A changed, missing or corrupt cache falls back to counting. Errors are never cached.
    """
    ref = rasters.locate(src)
    try:
        cache = cache_path(ref)
    except FileNotFoundError as e:
        raise ClassMapError(f"could not read {ref.name}: not found") from e
    hit = _read_cache(cache)
    if hit is not None:
        return hit
    try:
        with ref.read() as p:
            result = count_classes(p, block_pixels=block_pixels)
    except OSError as e:
        raise ClassMapError(f"could not read {ref.name}: {e}") from e
    _write_cache(cache, result)
    return result


def _read_polygon_cache(cache: Path) -> dict | None:
    """The cached clipped result, or None if missing, corrupt or malformed (never raises)."""
    try:
        d = json.loads(cache.read_text())
        if d["version"] != CACHE_VERSION:
            return None
        r = d["result"]
        counts = {int(k): int(v) for k, v in r["counts"].items()}
        res = {"counts": dict(sorted(counts.items())), "nodata": int(r["nodata"]), "total": int(r["total"]),
               "polygon_pixels": int(r["polygon_pixels"]), "coverage": float(r["coverage"]),
               "pixel_area_m2": float(r["pixel_area_m2"])}
        return res if res["total"] == sum(counts.values()) and res["polygon_pixels"] > 0 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def polygon_cache_path(src: "Ref | Path | str", polygon_id: str) -> Path:
    """The clipped-count cache of this version of the source for one registered polygon."""
    return rasters.derived_file(rasters.locate(src), f".counts.{polygon_id}.json")


def cached_count_classes_in_polygon(src: "Ref | Path | str", geometry: BaseGeometry, polygon_id: str, *,
                                    block_pixels: int = BLOCK_PIXELS) -> dict:
    """``count_classes_in_polygon`` cached per (source version, polygon id), beside but apart from the whole-map cache.

    A changed, missing or corrupt cache falls back to counting. Errors are never cached.
    """
    ref = rasters.locate(src)
    try:
        cache = polygon_cache_path(ref, polygon_id)
    except FileNotFoundError as e:
        raise ClassMapError(f"could not read {ref.name}: not found") from e
    hit = _read_polygon_cache(cache)
    if hit is not None:
        return hit
    try:
        with ref.read() as p:
            result = count_classes_in_polygon(p, geometry, block_pixels=block_pixels)
    except OSError as e:
        raise ClassMapError(f"could not read {ref.name}: {e}") from e
    _write_cache(cache, result)
    return result


def grid_signature(path: Path) -> tuple:
    """CRS, transform and size: two maps share a grid only if all of these are identical."""
    try:
        with rasterio.open(path) as src:
            crs = src.crs.to_wkt() if src.crs else None
            return (crs, tuple(src.transform)[:6], src.width, src.height)
    except (rasterio.errors.RasterioError, OSError, ValueError) as e:
        raise ClassMapError(f"could not read {Path(path).name}: {e}") from e


def transition_matrix(path_a: Path, path_b: Path, *, mask: BaseGeometry | None = None,
                      block_pixels: int = BLOCK_PIXELS) -> dict:
    """Pixels that went from each class in A to each class in B, read in aligned strips.

    Pixels that are nodata in either map are left out and counted in ``excluded``. Returns
    ``{"available": True, "codes": [...], "matrix": [[from][to]], "excluded": n, "total": n}``, or
    ``{"available": False, "reason": str}`` when the grids differ. ``codes`` is the union of codes that occur.

    With ``mask`` (a WGS84 geometry) only pixels whose centre lies inside it are looked at, and only the raster
    window under its bounding box is read. Pixels outside the mask are not counted at all: they are neither in
    ``matrix`` nor in ``excluded``.
    """
    try:
        if grid_signature(path_a) != grid_signature(path_b):
            return {"available": False, "reason": "The two maps are not on the same grid (CRS, extent or "
                    "pixel size differ), so pixels cannot be matched one to one. Per-class totals are still shown."}
        hist = np.zeros(256 * 256, np.int64)
        excluded = 0
        with rasterio.open(path_a) as a, rasterio.open(path_b) as b:
            for src in (a, b):
                if src.count != 1:
                    raise ClassMapError(f"{Path(src.name).name} is not a single-band class map")
            nds = [_nodata_codes(s) for s in (a, b)]
            geom = None
            if mask is None:
                strips = _strips(a.width, a.height, block_pixels)
            else:
                if a.crs is None:
                    raise ClassMapError(f"{Path(a.name).name} has no coordinate system")
                geom = _to_raster_crs(a, mask)
                strips = _window_strips(a, _pixel_window(a, geom), block_pixels)
            for win in strips:
                ba, bb = a.read(1, window=win), b.read(1, window=win)
                if ba.dtype != np.uint8 or bb.dtype != np.uint8:
                    raise ClassMapError("class maps must be 8-bit")
                bad = np.isin(ba, list(nds[0])) | np.isin(bb, list(nds[1]))
                keep = ~bad
                if geom is not None:      # outside the polygon: not counted at all (unlike nodata, which is "excluded")
                    inside = rasterize([(geom, 1)], out_shape=ba.shape, fill=0, dtype="uint8",
                                       transform=window_transform(win, a.transform), all_touched=False).astype(bool)
                    bad &= inside
                    keep &= inside
                excluded += int(bad.sum())
                hist += np.bincount((ba[keep].astype(np.int32) << 8) | bb[keep], minlength=256 * 256)
    except ClassMapError:
        raise
    except (rasterio.errors.RasterioError, OSError, ValueError) as e:
        raise ClassMapError(f"could not compare the maps: {e}") from e
    h = hist.reshape(256, 256)
    codes = sorted(set(np.nonzero(h.sum(1))[0].tolist()) | set(np.nonzero(h.sum(0))[0].tolist()))
    matrix = [[int(h[i, j]) for j in codes] for i in codes]
    return {"available": True, "codes": [int(c) for c in codes], "matrix": matrix,
            "excluded": excluded, "total": int(h.sum())}


def _window_strips(src, block: tuple[int, int, int, int], block_pixels: int):
    """Strips of at most ``block_pixels`` over the part of the pixel block ``(col0, row0, col1, row1)`` on the raster."""
    col0, row0 = max(0, block[0]), max(0, block[1])
    col1, row1 = min(src.width, block[2]), min(src.height, block[3])
    if col1 <= col0 or row1 <= row0:
        return
    rows = max(1, block_pixels // (col1 - col0))
    for top in range(row0, row1, rows):
        yield Window(col0, top, col1 - col0, min(rows, row1 - top))


def top_changes(codes: list[int], matrix: list[list[int]], limit: int = 10) -> list[dict]:
    """The largest off-diagonal cells by pixel count, with the share of the source class that moved."""
    rows = [sum(r) for r in matrix]
    out = []
    for i, ci in enumerate(codes):
        for j, cj in enumerate(codes):
            if i != j and matrix[i][j] > 0:
                out.append({"from": ci, "to": cj, "pixels": matrix[i][j],
                            "share": matrix[i][j] / rows[i] * 100 if rows[i] else 0.0})
    out.sort(key=lambda r: (-r["pixels"], r["from"], r["to"]))
    return out[:limit]
