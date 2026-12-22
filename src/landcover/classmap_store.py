"""The class map store: finished months, shared between jobs and machines.

Layout (kind ``classmaps``)::

    <aoi hash>/aoi.geojson                         the exact polygon, written once
    <aoi hash>/v<version>/<model key>/YYYYMM_class.tif
                                      YYYYMM_quality.tif
                                      YYYYMM_sentinel.tif (newly classified months)
                                      YYYYMM_class.json   (refined and yearly runs)
                                      YYYYMM_urban_class.tif, YYYYMM_urban_class.json (urban greenery variant)
                                      YYYYMM.stats.json   (written last: its presence means "complete")

``<model key>`` is the stage-1 run id, or ``<stage-1>__<refine>`` when refinement was applied, with
``__<variant>`` appended for an output variant such as ``urban-greenery-v1``. Every file is
written atomically (``Ref.write``), so two writers of the same entry just race to the same content and no
locking is needed. There is no eviction: delete a folder by hand to purge it.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterable

from shapely.geometry.base import BaseGeometry

from .aoi import Aoi, geometry_id
from .paths import artifact
from .storage import Ref

AOI_FILE = "aoi.geojson"
STATS_SUFFIX = ".stats.json"


def run_id(run: "str | Path | Ref") -> str:
    """The run id of a run ref, id, path or URI."""
    return run.name if isinstance(run, Ref) else Path(str(run)).name


def model_key(model_run: "str | Path | Ref", refine_run: "str | Path | Ref | None" = None,
              variant: str | None = None) -> str:
    """Stage-1 run id, or ``<stage-1>__<refine>`` when refinement was applied, plus ``__<variant>`` for an
    output variant (e.g. the urban greenery cleanup), so variant entries never mix with plain ones."""
    key = run_id(model_run)
    if refine_run:
        key = f"{key}__{run_id(refine_run)}"
    return f"{key}__{variant}" if variant else key


def area_ref(aoi: BaseGeometry) -> Ref:
    """The folder of an area (all versions and models), named by the polygon's content hash."""
    return artifact("classmaps", geometry_id(aoi))


def entry_ref(aoi: BaseGeometry, model_run: "str | Path | Ref", refine_run: "str | Path | Ref | None",
              version: int, variant: str | None = None) -> Ref:
    """The store folder for this area, pipeline version, model and output variant."""
    return area_ref(aoi) / f"v{version}" / model_key(model_run, refine_run, variant)


def _stem(year: int, month: int) -> str:
    return f"{year}{month:02d}"


def is_complete(entry: Ref, year: int, month: int) -> bool:
    """A month is in the store only when its stats file is (it is published last)."""
    return (entry / f"{_stem(year, month)}{STATS_SUFFIX}").exists()


def _month_files(entry: Ref, year: int, month: int) -> list[Ref]:
    stem = _stem(year, month)
    return [r for r in entry.list(delimiter=True).objects
            if r.name.startswith((f"{stem}_", f"{stem}."))]


def copy_entry(entry: Ref, year: int, month: int, out_dir: Path, name: str) -> list[Path]:
    """Copy the month's files into ``out_dir`` as ``<name>_YYYYMM_*``. Each file appears atomically and the
    stats file last, so a results folder never shows a month as complete before its rasters are there.

    Raises ``FileNotFoundError`` (copying nothing) when the entry lacks its class map or quality raster."""
    stem = _stem(year, month)
    sources = sorted(_month_files(entry, year, month), key=lambda r: r.name.endswith(STATS_SUFFIX))
    have = {r.name for r in sources}
    for needed in (f"{stem}_class.tif", f"{stem}_quality.tif", f"{stem}{STATS_SUFFIX}"):
        if needed not in have:
            raise FileNotFoundError(f"{entry}: {needed} is missing")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src in sources:
        dest = out_dir / f"{name}_{stem}{src.name[len(stem):]}"
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=f".{dest.name}.", suffix=".tmp")
        os.close(fd)
        try:
            with src.read() as p:
                shutil.copyfile(p, tmp)
            if dest.name.endswith("_class.json"):
                _rename_in_manifest(Path(tmp), name, stem)
            os.replace(tmp, dest)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        copied.append(dest)
    return copied


def _rename_in_manifest(path: Path, name: str, stem: str) -> None:
    """A refined-class manifest points at its class map and quality raster by file name: follow the new names."""
    meta = json.loads(path.read_text())
    for key in ("class_map", "quality"):
        old = meta.get(key)
        if isinstance(old, str) and (at := old.rfind(f"_{stem}_")) >= 0:
            meta[key] = name + old[at:]
    path.write_text(json.dumps(meta, indent=2))


def publish(entry: Ref, aoi: BaseGeometry, year: int, month: int, files: Iterable[Path]) -> None:
    """Put the month's files into ``entry`` (named ``YYYYMM_*``); the stats file goes last.

    An existing entry is invalidated first, so an overwrite that dies half way is a miss, never a mix.
    """
    stem = _stem(year, month)
    (area_ref(aoi) / AOI_FILE).put_if_absent(json.dumps(Aoi(aoi).geojson()).encode())
    stats_ref = entry / f"{stem}{STATS_SUFFIX}"
    stats_ref.delete()
    ordered = sorted((Path(f) for f in files), key=lambda f: f.name.endswith(STATS_SUFFIX))
    for f in ordered:
        at = f.name.rfind(f"_{stem}")
        if at < 0:
            raise ValueError(f"{f.name} is not a file of month {stem}")
        with (entry / f"{stem}{f.name[at + 1 + len(stem):]}").write() as dest:
            shutil.copyfile(f, dest)
