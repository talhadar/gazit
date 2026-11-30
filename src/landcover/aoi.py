"""Area of interest: GeoJSON normalisation, tile selection, month plan and the tile-by-month plan.

Pure geometry/date logic with no network access. The tile grid is the committed
``data/tile_grid.geojson`` (see ``scripts/make_tile_grid.py``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
import shapely
from shapely.ops import unary_union
from shapely.validation import make_valid

from .paths import composite_path

GRID_PATH = Path(__file__).parent / "data" / "tile_grid.geojson"
RESOLUTION_M = 10
EXACT_COVER_MAX_TILES = 14  # exhaustive minimal-cover search up to this many candidate tiles
_COVER_TOL = 1e-9  # fraction of the AOI area allowed to remain uncovered (numerical slack)
_MIN_OVERLAP_FRAC = 1e-9  # a tile must cover more than this fraction of the AOI to count as intersecting


class AoiError(ValueError):
    """The area of interest or date range cannot be used."""


# --------------------------------------------------------------------------- GeoJSON -> polygon

@dataclass
class Aoi:
    geometry: BaseGeometry  # Polygon or MultiPolygon, WGS84 lon/lat
    warnings: list[str] = field(default_factory=list)

    def geojson(self) -> dict:
        return {"type": "Feature", "properties": {}, "geometry": mapping(self.geometry)}


_EPSG_RE = re.compile(r"(?:EPSG[:/]+(?:[\d.]+:)?:?|epsg\.io/)(\d+)\s*$", re.I)


def _crs_from_member(crs: Any) -> str | None:
    """Legacy GeoJSON ``crs`` member -> 'EPSG:n' (None for WGS84 lon/lat)."""
    if crs is None:
        return None
    try:
        name = crs["properties"]["name"]
    except (KeyError, TypeError):
        raise AoiError("unsupported crs member (expected a named crs)")
    if re.search(r"CRS84", name, re.I):
        return None
    m = _EPSG_RE.search(name)
    if not m:
        raise AoiError(f"unsupported crs name: {name!r}")
    code = int(m.group(1))
    return None if code in (4326, 84) else f"EPSG:{code}"


def _collect_polygons(obj: dict, crs: str | None, polys: list, dropped: list[str], depth: int = 0) -> None:
    """Walk FeatureCollection / Feature / geometry (incl. GeometryCollection), collecting polygons."""
    if not isinstance(obj, dict) or depth > 20:
        raise AoiError("not a GeoJSON object")
    kind = obj.get("type")
    crs = _crs_from_member(obj["crs"]) if "crs" in obj else crs
    if kind == "FeatureCollection":
        for f in obj.get("features") or []:
            _collect_polygons(f, crs, polys, dropped, depth + 1)
    elif kind == "Feature":
        if obj.get("geometry"):
            _collect_polygons(obj["geometry"], crs, polys, dropped, depth + 1)
    elif kind == "GeometryCollection":
        for g in obj.get("geometries") or []:
            _collect_polygons(g, crs, polys, dropped, depth + 1)
    elif kind in ("Polygon", "MultiPolygon"):
        polys.append((shape(obj), crs))
    elif kind in ("Point", "MultiPoint", "LineString", "MultiLineString"):
        dropped.append(kind)
    else:
        raise AoiError(f"unsupported GeoJSON type: {kind!r}")


def _to_wgs84(geom: BaseGeometry, crs: str | None) -> BaseGeometry:
    if crs is None:
        return geom
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    def fwd(xy):
        x, y = t.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])
    return shapely.transform(geom, fwd)


def _only_polygons(g: BaseGeometry) -> BaseGeometry:
    if isinstance(g, (Polygon, MultiPolygon)):
        return g
    polys = [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon)) and not p.is_empty]
    return unary_union(polys) if polys else Polygon()


def parse_aoi(obj: dict) -> Aoi:
    """Normalise GeoJSON (FeatureCollection, Feature or bare geometry) to one WGS84 polygon.

    All polygons are unioned; points and lines are dropped with a warning; a legacy ``crs``
    member is honoured by reprojecting to WGS84. Raises ``AoiError`` if no polygon remains.
    """
    polys: list = []
    dropped: list[str] = []
    _collect_polygons(obj, None, polys, dropped)
    warnings: list[str] = []
    if dropped:
        counts = {k: dropped.count(k) for k in dict.fromkeys(dropped)}
        warnings.append("ignored non-polygon geometries: " + ", ".join(f"{n} x {k}" for k, n in counts.items()))
    if not polys:
        raise AoiError("the file contains no polygon" + (" (only points/lines)" if dropped else ""))
    parts = []
    for geom, crs in polys:
        g = _to_wgs84(geom, crs)
        if not g.is_valid:
            g = make_valid(g)
        parts.append(g)
    union = _only_polygons(unary_union(parts))
    if union.is_empty or union.area == 0:
        raise AoiError("the polygons have no area")
    minx, miny, maxx, maxy = union.bounds
    if not (-180 <= minx and maxx <= 180 and -90 <= miny and maxy <= 90):
        raise AoiError("coordinates are outside lon/lat range; declare the coordinate system with a crs member")
    return Aoi(union, warnings)


def load_aoi(path: "Path | str") -> Aoi:
    """Read an AOI GeoJSON from a local path or an ``s3://`` URI."""
    from .paths import location
    try:
        with location(path).read() as p:
            obj = json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise AoiError(f"{path}: not valid JSON ({e})")
    return parse_aoi(obj)


# --------------------------------------------------------------------------- tile grid

@dataclass(frozen=True)
class GridTile:
    name: str
    epsg: int
    geometry: BaseGeometry = field(compare=False, repr=False)


@lru_cache(maxsize=4)
def load_grid(path: Path = GRID_PATH) -> tuple[GridTile, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(GridTile(f["properties"]["tile"], int(f["properties"]["epsg"]), shape(f["geometry"]))
                 for f in data["features"])


@dataclass
class TileSelection:
    selected: list[GridTile]
    redundant: list[GridTile]
    uncovered_fraction: float  # share of the AOI outside the grid (should be ~0)


def intersecting_tiles(aoi: BaseGeometry, grid: tuple[GridTile, ...] | None = None) -> list[GridTile]:
    """Tiles overlapping the AOI by more than a sliver (edge contact alone does not count)."""
    grid = load_grid() if grid is None else grid
    out = [t for t in grid if t.geometry.intersects(aoi)
           and t.geometry.intersection(aoi).area > aoi.area * _MIN_OVERLAP_FRAC]
    return sorted(out, key=lambda t: t.name)


def target_epsg(aoi: BaseGeometry) -> int:
    """EPSG code of the UTM zone containing the AOI centroid (WGS84 / UTM, N or S)."""
    c = aoi.centroid
    zone = min(60, max(1, int((c.x + 180) // 6) + 1))
    return (32600 if c.y >= 0 else 32700) + zone


def select_tiles(aoi: BaseGeometry, grid: tuple[GridTile, ...] | None = None,
                 target: int | None = None) -> TileSelection:
    """Smallest set of tiles covering the AOI; the other intersecting tiles are 'redundant'.

    Among equally small covers, the one with most tiles in the target UTM zone wins (those are
    merged without resampling), then the alphabetically first. Exhaustive for up to
    ``EXACT_COVER_MAX_TILES`` candidates, greedy beyond.
    """
    cands = intersecting_tiles(aoi, grid)
    if not cands:
        return TileSelection([], [], 1.0)
    target = target_epsg(aoi) if target is None else target
    pieces = [t.geometry.intersection(aoi) for t in cands]
    reachable = unary_union(pieces)
    goal = reachable.area
    tol = _COVER_TOL * aoi.area

    def covered(idx) -> float:
        return unary_union([pieces[i] for i in idx]).area

    chosen: tuple[int, ...] | None = None
    if len(cands) <= EXACT_COVER_MAX_TILES:
        for size in range(1, len(cands) + 1):
            ok = [c for c in combinations(range(len(cands)), size) if goal - covered(c) <= tol]
            if ok:
                chosen = min(ok, key=lambda c: (-sum(cands[i].epsg == target for i in c),
                                                [cands[i].name for i in c]))
                break
    if chosen is None:  # greedy fallback for very large areas
        left, picked = reachable, []
        while left.area > tol:
            best = max(range(len(cands)), key=lambda i: (round(pieces[i].intersection(left).area, 12),
                                                         cands[i].epsg == target,
                                                         [-ord(ch) for ch in cands[i].name]))
            if best in picked or pieces[best].intersection(left).area <= 0:
                break
            picked.append(best)
            left = left.difference(pieces[best])
        chosen = tuple(sorted(picked))
    selected = [cands[i] for i in chosen]
    redundant = [t for i, t in enumerate(cands) if i not in chosen]
    return TileSelection(selected, redundant, max(0.0, 1 - goal / aoi.area))


# --------------------------------------------------------------------------- dates

@dataclass(frozen=True)
class MonthEntry:
    year: int
    month: int
    future: bool = False


_DATE_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")


def parse_date(s: str | date) -> date:
    """'YYYY-MM-DD' or 'YYYY-MM' (first of the month)."""
    if isinstance(s, date):
        return s
    m = _DATE_RE.match(s.strip())
    if not m:
        raise AoiError(f"invalid date {s!r}; use YYYY-MM-DD or YYYY-MM")
    try:
        return date(int(m[1]), int(m[2]), int(m[3] or 1))
    except ValueError:
        raise AoiError(f"invalid date {s!r}")


MONTHS_MODES = ("range", "endpoints")


def check_months_mode(months_mode: str | None) -> str:
    """``None`` means ``range``; anything outside MONTHS_MODES is an error."""
    if months_mode is None:
        return "range"
    if months_mode not in MONTHS_MODES:
        raise AoiError(f"unknown months mode {months_mode!r}; use one of {', '.join(MONTHS_MODES)}")
    return months_mode


def month_plan(date_from: str | date, date_to: str | date, today: date | None = None,
               months_mode: str | None = "range") -> list[MonthEntry]:
    """Whole calendar months touched by [from, to], in order. Months after ``today`` are flagged.

    ``months_mode="endpoints"`` returns only the from-month and the to-month.
    """
    months_mode = check_months_mode(months_mode)
    d0, d1 = parse_date(date_from), parse_date(date_to)
    if d1 < d0:
        raise AoiError(f"to-date {d1} is before from-date {d0}")
    today = today or date.today()
    if months_mode == "endpoints":
        this_month = (today.year, today.month)
        for label, d, advice in (("start", d0, "start"), ("end", d1, "end")):
            if (d.year, d.month) > this_month:
                raise AoiError(f"The {label} month {d.year}-{d.month:02d} is in the future and cannot have data; "
                               f"pick an earlier {advice} date.")
        if (d0.year, d0.month) == (d1.year, d1.month):
            raise AoiError(f"The start and end dates are both in {d0.year}-{d0.month:02d}; "
                           "pick dates in two different months to compare.")
        return [MonthEntry(d.year, d.month, (d.year, d.month) > (today.year, today.month)) for d in (d0, d1)]
    out, y, m = [], d0.year, d0.month
    while (y, m) <= (d1.year, d1.month):
        out.append(MonthEntry(y, m, (y, m) > (today.year, today.month)))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def months_by_year(months: list[MonthEntry]) -> dict[int, list[int]]:
    """Group a month plan by calendar year (the composite command takes one year at a time)."""
    out: dict[int, list[int]] = {}
    for e in months:
        out.setdefault(e.year, []).append(e.month)
    return out


# --------------------------------------------------------------------------- plan

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    """Folder/file-safe form of an area name."""
    s = _SAFE_RE.sub("_", name.strip()).strip("._-")
    if not s:
        raise AoiError("area name is empty after removing unusable characters")
    return s[:80]


def build_plan(aoi: Aoi, date_from: str | date, date_to: str | date, name: str | None = None,
               today: date | None = None, grid: tuple[GridTile, ...] | None = None,
               is_cached=None, months_mode: str | None = "range") -> dict:
    """The tile-by-month plan as a JSON-able dict.

    ``is_cached(tile, year, month) -> bool`` defaults to checking for the full-tile composite on disk.
    """
    is_cached = is_cached or (lambda t, y, m: composite_path(t, y, m).exists())
    months_mode = check_months_mode(months_mode)
    months = month_plan(date_from, date_to, today, months_mode)
    epsg = target_epsg(aoi.geometry)
    sel = select_tiles(aoi.geometry, grid, epsg)
    warnings = list(aoi.warnings)
    if sel.uncovered_fraction > 1e-6:
        warnings.append(f"{sel.uncovered_fraction:.1%} of the area lies outside the tile grid")
    for e in months:
        if e.future:
            warnings.append(f"{e.year}-{e.month:02d} is in the future and cannot have data")
    composites = []
    for t in sel.selected:
        for e in months:
            status = "future" if e.future else ("cached" if is_cached(t.name, e.year, e.month) else "to_download")
            composites.append({"tile": t.name, "year": e.year, "month": e.month, "status": status})
    cached = sum(c["status"] == "cached" for c in composites)
    todo = sum(c["status"] == "to_download" for c in composites)
    future = sum(c["status"] == "future" for c in composites)
    summary = {"composites": cached + todo, "cached": cached, "to_build": todo, "future": future}
    line = f"{summary['composites']} composites, {cached} cached, {todo} to build"
    if future:
        line += f", {future} in the future (skipped)"
    c = aoi.geometry.centroid
    return {
        "name": safe_name(name) if name else None,
        "bbox": list(aoi.geometry.bounds),
        "centroid": [c.x, c.y],
        "projection": {"epsg": epsg, "resolution_m": RESOLUTION_M},
        "tiles": {"selected": [{"tile": t.name, "epsg": t.epsg} for t in sel.selected],
                  "redundant": [{"tile": t.name, "epsg": t.epsg} for t in sel.redundant]},
        "months_mode": months_mode,
        "months": [{"year": e.year, "month": e.month, "future": e.future} for e in months],
        "months_by_year": {str(y): ms for y, ms in months_by_year(months).items()},
        "composites": composites,
        "summary": summary,
        "summary_text": line,
        "warnings": warnings,
    }
