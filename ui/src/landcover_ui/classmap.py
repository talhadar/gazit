"""Class-map analysis: pixel counts per class. No knowledge of the web layer.

Rasters are read in row strips of a fixed pixel budget, so memory stays flat however large the map is.
Nodata is 255; every other pixel is "classified".
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
from rasterio.windows import Window

from landcover.storage import Ref

from . import rasters

NODATA = 255
BLOCK_PIXELS = 1 << 22        # ~4 M pixels (4 MB as uint8) per read


class ClassMapError(ValueError):
    """The file could not be read as a class map."""


def _strips(width: int, height: int, block_pixels: int):
    rows = max(1, block_pixels // max(1, width))
    for top in range(0, height, rows):
        yield Window(0, top, width, min(rows, height - top))


def count_classes(path: Path, *, block_pixels: int = BLOCK_PIXELS) -> dict:
    """Pixels per class code in a class map.

    Returns ``{"counts": {code: pixels}, "nodata": n, "total": classified}``; ``counts`` holds only codes that
    occur, sorted by code. ``total`` is the sum of ``counts`` (nodata is not part of it).
    """
    try:
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ClassMapError(f"{Path(path).name} is not a single-band class map")
            nodata = {NODATA}
            if src.nodata is not None and float(src.nodata).is_integer() and 0 <= src.nodata <= 255:
                nodata.add(int(src.nodata))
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
                   "result": {"counts": {str(k): v for k, v in result["counts"].items()},
                              "nodata": result["nodata"], "total": result["total"]}}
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


def grid_signature(path: Path) -> tuple:
    """CRS, transform and size: two maps share a grid only if all of these are identical."""
    try:
        with rasterio.open(path) as src:
            crs = src.crs.to_wkt() if src.crs else None
            return (crs, tuple(src.transform)[:6], src.width, src.height)
    except (rasterio.errors.RasterioError, OSError, ValueError) as e:
        raise ClassMapError(f"could not read {Path(path).name}: {e}") from e


def transition_matrix(path_a: Path, path_b: Path, *, block_pixels: int = BLOCK_PIXELS) -> dict:
    """Pixels that went from each class in A to each class in B, read in aligned strips.

    Pixels that are nodata in either map are left out and counted in ``excluded``. Returns
    ``{"available": True, "codes": [...], "matrix": [[from][to]], "excluded": n, "total": n}``, or
    ``{"available": False, "reason": str}`` when the grids differ. ``codes`` is the union of codes that occur.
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
            nds = [{NODATA} | ({int(s.nodata)} if s.nodata is not None and float(s.nodata).is_integer()
                               and 0 <= s.nodata <= 255 else set()) for s in (a, b)]
            for win in _strips(a.width, a.height, block_pixels):
                ba, bb = a.read(1, window=win), b.read(1, window=win)
                if ba.dtype != np.uint8 or bb.dtype != np.uint8:
                    raise ClassMapError("class maps must be 8-bit")
                bad = np.isin(ba, list(nds[0])) | np.isin(bb, list(nds[1]))
                excluded += int(bad.sum())
                keep = ~bad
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
