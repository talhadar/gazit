"""File picker: find and open existing class maps, but only inside the data and runs folders and the results
folders that jobs recorded (``output_dir``).

Every path that comes from the browser goes through :func:`resolve_allowed`, which resolves symlinks and
``..`` first and only then checks that the result sits under one of the allowed roots.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import rasterio
import rasterio.errors


SUFFIXES = {".tif", ".tiff"}
MAX_SCAN = 4000          # raster headers examined per listing
IMAGE_BANDS = 7
QUALITY_BANDS = 2
_YM = re.compile(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(?!\d)")


class PickerError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def data_root() -> Path:
    from landcover.paths import local_dir
    jobs = local_dir("jobs")
    return jobs.parent if jobs is not None else Path(".")


def predictions_root() -> Path:
    """Where run predictions (class maps) live; the picker's "runs" folder."""
    from landcover.paths import local_dir
    return local_dir("predictions") or Path(".")


def roots() -> dict[str, Path]:
    return {"data": data_root(), "runs": predictions_root()}


def _resolved_roots(output_roots: Iterable[Path | str] = ()) -> dict[str, Path]:
    """The allowed roots that exist: data, runs, then each job results folder in ``output_roots``.

    A results folder is labelled ``output:<n>`` and left out when another root already contains it.
    """
    out = {}
    for label, p in roots().items():
        try:
            out[label] = p.resolve(strict=True)
        except OSError:
            continue                      # a folder that does not exist offers nothing
    n = 0
    for raw in output_roots:
        try:
            p = Path(raw).resolve(strict=True)
        except (OSError, ValueError):
            continue
        if p.is_dir() and not any(p.is_relative_to(r) for r in out.values()):
            n += 1
            out[f"output:{n}"] = p
    return out


def job_label(src: Path, output_roots: Iterable[Path | str] = ()) -> str:
    """The job folder a class map sits in: relative to its data or runs folder, or led by the results folder's name."""
    for label, root in _resolved_roots(output_roots).items():
        if src.is_relative_to(root):
            return _label_under(label, root, src)
    return src.parent.name


def resolve_allowed(path: str, output_roots: Iterable[Path | str] = ()) -> Path:
    """The resolved file for ``path``, or a :class:`PickerError` (403 outside the roots, 404 missing, 422 not a raster)."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise PickerError(422, "missing file path")
    try:
        p = Path(path).resolve(strict=False)
    except (OSError, ValueError):
        raise PickerError(422, "invalid file path")
    if not any(p.is_relative_to(r) for r in _resolved_roots(output_roots).values()):
        raise PickerError(403, "only files in the data and runs folders and job results folders can be opened")
    if p.suffix.lower() not in SUFFIXES:
        raise PickerError(422, "only GeoTIFF rasters can be opened")
    if not p.is_file():
        raise PickerError(404, "file not found")
    return p


def classify(path: Path) -> str | None:
    """``"class"`` for a single-band uint8 map, ``"image"`` for the 7-band composite layout or the
    2-band uint8 (day, quality) raster, else ``None``."""
    try:
        with rasterio.open(path) as src:
            if src.count == 1 and src.dtypes[0] == "uint8":
                return "class"
            if src.count == IMAGE_BANDS or (src.count == QUALITY_BANDS and src.dtypes[0] == "uint8"):
                return "image"
    except (rasterio.errors.RasterioError, OSError):
        pass
    return None


def year_month(path: Path) -> tuple[int, int] | None:
    m = _YM.search(path.stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def class_and_image(path: Path) -> tuple[Path, Path | None]:
    """The class map at ``path`` and, if one sits beside it (``X_class.tif`` -> ``X.tif``), its quality raster
    (``X_class.tif`` -> ``X_quality.tif``) or, for older outputs, its 7-band image (``X.tif``).

    The image is never displayed; the pixel popup reads it for quality and acquisition date only.
    Anything that is not a class map is refused, so an image can never be opened by itself.
    """
    if classify(path) != "class":
        raise PickerError(422, f"{path.name} is not a class map")
    base = path.stem[:-6] if path.stem.endswith("_class") else None
    for suffix in ("_quality", ""):
        other = path.with_name(base + suffix + path.suffix) if base else None
        if other and other.is_file() and classify(other) == "image":
            return path, other
    return path, None


def area_name(path: Path) -> str:
    """The file-name text before the year and month (``field_202103_class.tif`` -> ``field``).

    A name with no year and month is its own area, minus a trailing ``_class``.
    """
    stem = path.stem
    m = _YM.search(stem)
    base = stem[:m.start()] if m else stem.removesuffix("_class")
    return base.strip("_- .") or stem


def _label_under(label: str, root: Path, p: Path) -> str:
    rel = p.parent.relative_to(root).as_posix()
    if label.startswith("output:"):
        return f"{root.name}/{rel}" if rel != "." else root.name
    return rel or "."


def list_class_maps(output_roots: Iterable[Path | str] = ()) -> dict:
    """Class maps under the allowed roots, grouped by area name across every job folder.

    Each group lists its maps oldest first (``month`` is ``YYYY-MM`` or ``None``); ``job`` is the folder the map
    sits in, which tells apart two maps of the same month that came from different jobs.
    """
    found, scanned, truncated = [], 0, False
    all_roots = _resolved_roots(output_roots)
    for label, root in all_roots.items():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in filenames:
                low = fn.lower()
                if Path(fn).suffix.lower() not in SUFFIXES or ".render." in low:
                    continue
                if scanned >= MAX_SCAN:
                    truncated = True
                    break
                scanned += 1
                p = Path(dirpath) / fn
                if classify(p) != "class":
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                ym = year_month(p)
                found.append({"path": str(p), "name": fn, "area": area_name(p), "root": label.split(":")[0],
                              "job": _label_under(label, root, p), "bytes": st.st_size,
                              "month": f"{ym[0]}-{ym[1]:02d}" if ym else None})
            if truncated:
                break
        if truncated:
            break
    groups: dict[str, list[dict]] = {}
    for r in found:
        groups.setdefault(r["area"], []).append(r)
    out = [{"area": a, "maps": sorted(maps, key=lambda r: (r["month"] or "", r["job"], r["name"]))}
           for a, maps in sorted(groups.items(), key=lambda kv: kv[0].lower())]
    return {"groups": out, "total": len(found), "truncated": truncated,
            "roots": {k: str(v) for k, v in all_roots.items()}}
