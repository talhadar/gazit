"""File picker: find and open existing class maps, but only inside the data and runs folders and the results
folders that jobs recorded (``output_dir``).

Every path that comes from the browser goes through :func:`resolve_allowed`, which resolves symlinks and
``..`` first and only then checks that the result sits under one of the allowed roots. Files are addressed by
:class:`~landcover.storage.Ref`, so a local path and an ``s3://`` URI (a job's S3 results folder, or the S3
predictions area) open the same way; S3 objects are classified by file name instead of being downloaded to look
at their headers.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import rasterio
import rasterio.errors

from landcover.storage import Ref

from . import rasters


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


def _s3_roots(output_roots: Iterable[Path | str] = ()) -> dict[str, Ref]:
    """S3 prefixes the picker may open from: job results folders on S3, and the predictions area when on S3."""
    from landcover.paths import artifact
    refs: list[Ref] = []
    try:
        pred = artifact("predictions")
        if pred.local_path() is None:
            refs.append(pred)
    except Exception:             # no usable storage config: nothing to offer
        pass
    for raw in output_roots:
        if str(raw).startswith("s3://"):
            try:
                refs.append(rasters.locate(str(raw)))
            except (ValueError, NotImplementedError):
                continue
    out: dict[str, Ref] = {}
    for r in refs:
        if not any(r.uri.rstrip("/") == o.uri.rstrip("/") or r.uri.startswith(o.uri.rstrip("/") + "/")
                   for o in out.values()):
            out[f"output:s3:{len(out) + 1}"] = r
    return out


def _s3_under(uri: str, root: Ref) -> bool:
    base = root.uri.rstrip("/")
    return uri == base or uri.startswith(base + "/")


def job_label(src: Ref, output_roots: Iterable[Path | str] = ()) -> str:
    """The job folder a class map sits in: relative to its data or runs folder, or led by the results folder's name."""
    lp = src.local_path()
    if lp is not None:
        for label, root in _resolved_roots(output_roots).items():
            if lp.is_relative_to(root):
                return _label_under(label, root, lp)
        return lp.parent.name
    for label, root in _s3_roots(output_roots).items():
        if _s3_under(src.uri, root):
            rel = src.parent.uri[len(root.uri.rstrip("/")):].strip("/")
            name = root.name or root.uri.rstrip("/").rsplit("/", 1)[-1]
            return f"{name}/{rel}" if rel else name
    return src.parent.name


def resolve_allowed(path: str, output_roots: Iterable[Path | str] = ()) -> Ref:
    """The ref for ``path`` (a local path or ``s3://`` URI), or a :class:`PickerError` (403 outside the roots,
    404 missing, 422 not a raster)."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise PickerError(422, "missing file path")
    if path.startswith("s3://"):
        try:
            ref = rasters.locate(path)
        except (ValueError, NotImplementedError):
            raise PickerError(422, "invalid file path")
        if not any(_s3_under(ref.uri, r) for r in _s3_roots(output_roots).values()):
            raise PickerError(403, "only files in the data and runs folders and job results folders can be opened")
        if ref.suffix.lower() not in SUFFIXES:
            raise PickerError(422, "only GeoTIFF rasters can be opened")
        try:
            found = ref.exists()
        except Exception:
            raise PickerError(502, "could not reach S3")
        if not found:
            raise PickerError(404, "file not found")
        return ref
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
    return rasters.locate(p)


def classify(path: "Ref | Path") -> str | None:
    """``"class"`` for a single-band uint8 map, ``"image"`` for the 7-band composite layout or the
    2-band uint8 (day, quality) raster, else ``None``. On S3 the file name decides (``_class`` / ``_quality``)."""
    ref = rasters.locate(path)
    lp = ref.local_path()
    if lp is None:
        stem = ref.name[: len(ref.name) - len(ref.suffix)]
        return "class" if stem.endswith("_class") else "image" if stem.endswith("_quality") else None
    try:
        with rasterio.open(lp) as src:
            if src.count == 1 and src.dtypes[0] == "uint8":
                return "class"
            if src.count == IMAGE_BANDS or (src.count == QUALITY_BANDS and src.dtypes[0] == "uint8"):
                return "image"
    except (rasterio.errors.RasterioError, OSError):
        pass
    return None


def _stem(ref: Ref) -> str:
    return ref.name[: len(ref.name) - len(ref.suffix)]


def year_month(path: "Ref | Path") -> tuple[int, int] | None:
    m = _YM.search(Path(path.name if isinstance(path, Ref) else path).stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def class_and_image(path: "Ref | Path") -> tuple[Ref, Ref | None]:
    """The class map at ``path`` and, if one sits beside it (``X_class.tif`` -> ``X.tif``), its quality raster
    (``X_class.tif`` -> ``X_quality.tif``) or, for older outputs, its 7-band image (``X.tif``).

    The image is never displayed; the pixel popup reads it for quality and acquisition date only.
    Anything that is not a class map is refused, so an image can never be opened by itself.
    """
    ref = rasters.locate(path)
    if classify(ref) != "class":
        raise PickerError(422, f"{ref.name} is not a class map")
    stem = _stem(ref)
    base = stem[:-6] if stem.endswith("_class") else None
    if base and base.endswith("_urban"):     # an urban greenery cleanup shares the plain map's quality raster
        base = base[:-6]
    for suffix in ("_quality", ""):
        other = ref.sibling(base + suffix + ref.suffix) if base else None
        if other is not None and other.exists() and classify(other) == "image":
            return ref, other
    return ref, None


def area_name(path: "Ref | Path") -> str:
    """The file-name text before the year and month (``field_202103_class.tif`` -> ``field``).

    A name with no year and month is its own area, minus a trailing ``_class``.
    """
    stem = Path(path.name if isinstance(path, Ref) else path).stem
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
    s3_roots = _s3_roots(output_roots)
    for label, root in s3_roots.items():
        if truncated:
            break
        try:
            objects = root.list().objects
        except Exception:                 # an unreachable bucket offers nothing, it does not fail the listing
            continue
        for ref in objects:
            if ref.suffix.lower() not in SUFFIXES or ".render." in ref.name.lower() or classify(ref) != "class":
                continue
            if scanned >= MAX_SCAN:
                truncated = True
                break
            scanned += 1
            info = ref.stat()
            ym = year_month(ref)
            found.append({"path": ref.uri, "name": ref.name, "area": area_name(ref), "root": "output",
                          "job": job_label(ref, output_roots), "bytes": info.size if info else 0,
                          "month": f"{ym[0]}-{ym[1]:02d}" if ym else None})
    groups: dict[str, list[dict]] = {}
    for r in found:
        groups.setdefault(r["area"], []).append(r)
    out = [{"area": a, "maps": sorted(maps, key=lambda r: (r["month"] or "", r["job"], r["name"]))}
           for a, maps in sorted(groups.items(), key=lambda kv: kv[0].lower())]
    return {"groups": out, "total": len(found), "truncated": truncated,
            "roots": {**{k: str(v) for k, v in all_roots.items()}, **{k: v.uri for k, v in s3_roots.items()}}}
