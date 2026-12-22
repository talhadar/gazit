"""Area of interest: GeoJSON normalisation, tile selection, month plan and the tile-by-month plan.

Pure geometry/date logic with no network access. The tile grid is the committed
``data/tile_grid.geojson`` (see ``scripts/make_tile_grid.py``).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
import shapely
from shapely.ops import unary_union
from shapely.validation import make_valid

from .lags import lag_months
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


def geometry_id(geom: BaseGeometry) -> str:
    """Content hash of a (normalised WGS84) geometry: ring direction and start vertex do not change it.

    Take it from the geometry ``parse_aoi`` returns. It ignores the area name and does no rounding, so
    moving a single vertex gives a different id.
    """
    canon = json.dumps(mapping(shapely.normalize(geom)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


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


def _collect_polygons(obj: dict, crs: str | None, polys: list, dropped: list[str], depth: int = 0,
                      names: list | None = None, name: str | None = None) -> None:
    """Walk FeatureCollection / Feature / geometry (incl. GeometryCollection), collecting polygons.

    ``names``, when given, gets one entry per collected polygon: the ``name`` property of the feature it
    sits in (None when it has none).
    """
    if not isinstance(obj, dict) or depth > 20:
        raise AoiError("not a GeoJSON object")
    kind = obj.get("type")
    crs = _crs_from_member(obj["crs"]) if "crs" in obj else crs
    if kind == "FeatureCollection":
        for f in obj.get("features") or []:
            _collect_polygons(f, crs, polys, dropped, depth + 1, names, name)
    elif kind == "Feature":
        props = obj.get("properties")
        fname = props.get("name") if isinstance(props, dict) else None
        fname = fname.strip() if isinstance(fname, str) and fname.strip() else name
        if obj.get("geometry"):
            _collect_polygons(obj["geometry"], crs, polys, dropped, depth + 1, names, fname)
    elif kind == "GeometryCollection":
        for g in obj.get("geometries") or []:
            _collect_polygons(g, crs, polys, dropped, depth + 1, names, name)
    elif kind in ("Polygon", "MultiPolygon"):
        polys.append((shape(obj), crs))
        if names is not None:
            names.append(name)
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


def _dropped_warning(dropped: list[str]) -> list[str]:
    if not dropped:
        return []
    counts = {k: dropped.count(k) for k in dict.fromkeys(dropped)}
    return ["ignored non-polygon geometries: " + ", ".join(f"{n} x {k}" for k, n in counts.items())]


def _check_lonlat(geom: BaseGeometry) -> None:
    minx, miny, maxx, maxy = geom.bounds
    if not (-180 <= minx and maxx <= 180 and -90 <= miny and maxy <= 90):
        raise AoiError("coordinates are outside lon/lat range; declare the coordinate system with a crs member")


def parse_aoi(obj: dict) -> Aoi:
    """Normalise GeoJSON (FeatureCollection, Feature or bare geometry) to one WGS84 polygon.

    All polygons are unioned; points and lines are dropped with a warning; a legacy ``crs``
    member is honoured by reprojecting to WGS84. Raises ``AoiError`` if no polygon remains.
    """
    polys: list = []
    dropped: list[str] = []
    _collect_polygons(obj, None, polys, dropped)
    warnings = _dropped_warning(dropped)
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
    _check_lonlat(union)
    return Aoi(union, warnings)


# --------------------------------------------------------------------------- single polygon

@dataclass
class SinglePolygon:
    geometry: BaseGeometry  # Polygon or MultiPolygon, WGS84 lon/lat, valid
    name: str
    warnings: list[str] = field(default_factory=list)


def parse_single_polygon(obj: dict, filename: str | None = None) -> SinglePolygon:
    """Strict form of ``parse_aoi`` for the statistics clip: exactly one Polygon or MultiPolygon.

    Same GeoJSON walk, legacy ``crs`` reprojection, repair and lon/lat check as ``parse_aoi``, but two or
    more polygon features are an error rather than a union. The name is the feature's ``name`` property,
    else ``filename``.
    """
    polys: list = []
    names: list = []
    dropped: list[str] = []
    _collect_polygons(obj, None, polys, dropped, names=names)
    warnings = _dropped_warning(dropped)
    if not polys:
        raise AoiError("the file contains no polygon" + (" (only points/lines)" if dropped else ""))
    if len(polys) > 1:
        raise AoiError(f"this file has {len(polys)} polygons; load one")
    g = _to_wgs84(polys[0][0], polys[0][1])
    if not g.is_valid:
        g = make_valid(g)
        warnings.append("the polygon was invalid (for example self-intersecting) and was repaired")
    g = _only_polygons(g)
    if g.is_empty or g.area == 0:
        raise AoiError("the polygon has no area")
    _check_lonlat(g)
    return SinglePolygon(g, names[0] or (filename or "").strip() or "polygon", warnings)


_GEOD = Geod(ellps="WGS84")


def geodesic_area_m2(geom: BaseGeometry) -> float:
    """Exact area of a WGS84 lon/lat Polygon or MultiPolygon on the ellipsoid, in square metres."""
    def ring(r) -> float:
        xs, ys = r.xy
        return abs(_GEOD.polygon_area_perimeter(xs, ys)[0])
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    return float(sum(ring(p.exterior) - sum(ring(h) for h in p.interiors) for p in parts))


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


DEFAULT_START = "2020-01"  # every plan starts here unless a start month is given; defined only here
EVERY_MONTHS_CHOICES = (1, 6, 12)  # sampling cadence: monthly, twice a year (Jan/Jul), yearly (Jan)


def check_every_months(every_months: int) -> int:
    if isinstance(every_months, bool) or every_months not in EVERY_MONTHS_CHOICES:
        raise AoiError(f"every_months must be one of {', '.join(map(str, EVERY_MONTHS_CHOICES))}; got {every_months!r}")
    return every_months


def month_plan(end: str | date, every_months: int = 1, start: str | date | None = None,
               today: date | None = None) -> list[MonthEntry]:
    """Months sampled every ``every_months`` from the start month, up to the end month.

    The end month is a cutoff: it is included only if it falls on the schedule. Dates are rounded to
    their month; ``start`` defaults to ``DEFAULT_START``. An end before the first sample gives an
    empty list. Months after ``today`` are flagged ``future``.
    """
    every_months = check_every_months(every_months)
    d0, d1 = parse_date(DEFAULT_START if start is None else start), parse_date(end)
    today = today or date.today()
    out, i, last = [], d0.year * 12 + d0.month - 1, d1.year * 12 + d1.month - 1
    while i <= last:
        y, m = divmod(i, 12)
        out.append(MonthEntry(y, m + 1, (y, m + 1) > (today.year, today.month)))
        i += every_months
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


def listed_composites() -> Callable[[str, int, int], bool]:
    """``is_cached`` that lists each tile's composite folder once, instead of one lookup per composite: on S3 a
    yearly plan needs up to 12 composites per month, and a lookup each takes seconds in total."""
    names: dict[str, set[str]] = {}

    def is_cached(tile: str, year: int, month: int) -> bool:
        ref = composite_path(tile, year, month)
        if tile not in names:
            names[tile] = {r.name for r in ref.parent.list(delimiter=True).objects}
        return ref.name in names[tile]
    return is_cached


def build_plan(aoi: Aoi, end: str | date, every_months: int = 1, start: str | date | None = None,
               name: str | None = None, today: date | None = None,
               grid: tuple[GridTile, ...] | None = None, is_cached=None,
               lag_offsets: "list[int] | None" = None) -> dict:
    """The tile-by-month plan as a JSON-able dict.

    ``is_cached(tile, year, month) -> bool`` defaults to checking for the full-tile composite in storage
    (one listing per tile).

    With ``lag_offsets`` (a seasonal model) every past month also needs the composites that many months
    earlier. They are listed once per tile and month, whatever number of months need them: each composite
    carries its ``roles`` (``anchor`` / ``lag``) and ``needed_by`` (the anchor months that use it as a lag),
    and the plan lists ``lag_months`` (the months that are lags only).
    """
    is_cached = is_cached or listed_composites()
    months = month_plan(end, every_months, start, today)
    start_d, end_d = parse_date(DEFAULT_START if start is None else start), parse_date(end)
    epsg = target_epsg(aoi.geometry)
    sel = select_tiles(aoi.geometry, grid, epsg)
    warnings = list(aoi.warnings)
    if sel.uncovered_fraction > 1e-6:
        warnings.append(f"{sel.uncovered_fraction:.1%} of the area lies outside the tile grid")
    if not months:
        warnings.append(f"the end month {end_d:%Y-%m} is before the first sample ({start_d:%Y-%m}); nothing to build")
    for e in months:
        if e.future:
            warnings.append(f"{e.year}-{e.month:02d} is in the future and cannot have data")
    needed_by: dict[tuple[int, int], list[list[int]]] = {}     # lag month -> anchor months using it
    if lag_offsets:
        for e in months:
            if not e.future:
                for ym in lag_months(e.year, e.month, lag_offsets):
                    needed_by.setdefault(ym, []).append([e.year, e.month])
    anchor_ym = {(e.year, e.month): e for e in months}
    cols = sorted(set(anchor_ym) | set(needed_by))
    composites = []
    for t in sel.selected:
        for y, m in cols:
            e = anchor_ym.get((y, m))
            future = e is not None and e.future
            status = "future" if future else ("cached" if is_cached(t.name, y, m) else "to_download")
            c = {"tile": t.name, "year": y, "month": m, "status": status}
            if lag_offsets:
                c["roles"] = (["anchor"] if e is not None else []) + (["lag"] if (y, m) in needed_by else [])
                c["needed_by"] = needed_by.get((y, m), [])
            composites.append(c)
    cached = sum(c["status"] == "cached" for c in composites)
    todo = sum(c["status"] == "to_download" for c in composites)
    future = sum(c["status"] == "future" for c in composites)
    summary = {"composites": cached + todo, "cached": cached, "to_build": todo, "future": future}
    line = f"{summary['composites']} composites, {cached} cached, {todo} to build"
    if lag_offsets:
        lag = [c for c in composites if "lag" in c["roles"]]
        summary.update(lag_composites=len(lag), lag_cached=sum(c["status"] == "cached" for c in lag),
                       lag_to_build=sum(c["status"] == "to_download" for c in lag))
        line += (f" (including {summary['lag_composites']} lag composites: {summary['lag_cached']} cached, "
                 f"{summary['lag_to_build']} to build)")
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
        "every_months": every_months,
        "start": f"{start_d:%Y-%m}",
        "end": f"{end_d:%Y-%m}",
        "months": [{"year": e.year, "month": e.month, "future": e.future} for e in months],
        "months_by_year": {str(y): ms for y, ms in months_by_year(months).items()},
        "composites": composites,
        **({"lag_offsets": list(lag_offsets),
            "lag_months": [{"year": y, "month": m} for y, m in sorted(needed_by) if (y, m) not in anchor_ym]}
           if lag_offsets else {}),
        "summary": summary,
        "summary_text": line,
        "warnings": warnings,
    }
