"""GeoJSON -> one WGS84 statistics polygon (strict: exactly one Polygon or MultiPolygon), its content id and
geodesic area. A small self-contained subset of the v2 area handling."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid


class AoiError(ValueError):
    """The area of interest or date range cannot be used."""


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
