"""Place search through a Nominatim geocoder (OpenStreetMap). Two operations:

* ``search(text)`` -> light candidates, no geometry
* ``boundary(osm_ref)`` -> one WGS84 GeoJSON polygon Feature

All geocoder traffic goes through here so the app can identify itself, stay under one request per
second, and keep the geocoder address in configuration (``LANDCOVER_GEOCODER_URL``).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests
import shapely
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from landcover.aoi import load_grid
from landcover.paths import local_dir, storage

DEFAULT_GEOCODER_URL = "https://nominatim.openstreetmap.org"
USER_AGENT = "landcover-ui/0.1 (place search)"   # generic on purpose: no personal details
TIMEOUT_S = 10
MIN_INTERVAL_S = 1.0
MAX_RESULTS = 10
SEARCH_TTL_S = 3600          # in-memory search cache lifetime
# One 10 m pixel in degrees: the single simplification knob.
SIMPLIFY_TOLERANCE_DEG = 10 / 111_320
POINT_CATEGORIES = ("place", "natural")
NON_LATIN = re.compile(r"[^\x00-\u024F\u1E00-\u1EFF\s\W\d_]")   # any letter outside Latin scripts
OSM_REF = re.compile(r"^[NWR][0-9]{1,15}$")

_lock = threading.Lock()
_last_call = 0.0
_search_cache: dict[str, tuple[float, list[dict]]] = {}   # query -> (stored at, candidates)


_footprint = None


def grid_footprint():
    """The tile grid's outline, as one geometry (built once)."""
    global _footprint
    if _footprint is None:
        _footprint = unary_union([t.geometry for t in load_grid()])
    return _footprint


def grid_viewbox() -> str:
    """The grid's bounding box as a Nominatim ``viewbox`` (bias only: we never send ``bounded``)."""
    minx, miny, maxx, maxy = grid_footprint().bounds
    return f"{minx},{maxy},{maxx},{miny}"


class PlacesError(Exception):
    """A geocoder failure; ``message`` is safe to show to the user."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def geocoder_url() -> str:
    return os.environ.get("LANDCOVER_GEOCODER_URL", DEFAULT_GEOCODER_URL).rstrip("/")


def cache_dir() -> Path:
    """Boundary cache folder: always local, under the storage config's cache root."""
    return storage().resolved_cache_root / "places"


def _get(path: str, params: dict[str, Any]) -> Any:
    """One rate-limited GET. Callers queue on the lock rather than fail."""
    global _last_call
    with _lock:
        wait = _last_call + MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(geocoder_url() + path, params=params, timeout=TIMEOUT_S,
                             headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
        except requests.RequestException:
            raise PlacesError("offline", "Place search needs internet. Draw or upload the area instead.")
        finally:
            _last_call = time.monotonic()
    if r.status_code in (403, 429):
        raise PlacesError("busy", "Place search is busy. Try again in a minute.")
    if not r.ok:
        raise PlacesError("upstream", "Place search failed. Try again, or draw or upload the area.")
    try:
        return r.json()
    except ValueError:
        raise PlacesError("upstream", "Place search failed. Try again, or draw or upload the area.")


TYPE_LABELS = {
    "country": "Country", "state": "State", "region": "Region", "state_district": "District",
    "province": "Province", "county": "County", "municipality": "Municipality", "city": "City",
    "town": "Town", "village": "Village", "borough": "Borough", "suburb": "Suburb",
    "city_district": "City district", "neighbourhood": "Neighbourhood", "quarter": "Quarter",
    "hamlet": "Hamlet", "island": "Island",
}
# address keys that are not places in a parent chain
_NOT_PARENTS = {"country_code", "postcode", "house_number", "road"}


def _type_label(item: dict) -> str:
    raw = item.get("addresstype") or item.get("type") or item.get("category") or ""
    if raw in TYPE_LABELS:
        return TYPE_LABELS[raw]
    if raw in ("administrative", "yes", ""):
        return "Area" if raw else ""
    return raw.replace("_", " ").capitalize()


def _parents(item: dict, own_names: set[str]) -> list[str]:
    """Parent places, nearest first (e.g. ["Haifa District", "Israel"]), taken from the address details."""
    addr = item.get("address")
    if not isinstance(addr, dict):
        return []
    own_key = item.get("addresstype")
    out: list[str] = []
    for key, val in addr.items():                          # Nominatim lists small -> large
        if key in _NOT_PARENTS or key.startswith("ISO3166") or key == own_key:
            continue
        if not isinstance(val, str) or not val or val in own_names or val in out:
            continue
        out.append(val)
    return out


def _candidate(item: dict) -> dict | None:
    kind = item.get("osm_type")
    # Nodes are points with no outline, but a city/town is often only a node (e.g. Damascus): keep named
    # places so they can be found and flown to; ``point`` tells the UI to ask for a drawn area instead.
    # Named natural features (a hill, a peak) are points too: Ali al-Taher is only a ``natural=hill`` node
    # under its Latin spelling.
    point = kind == "node" and item.get("category") in POINT_CATEGORIES
    if kind not in ("relation", "way") and not point:
        return None
    try:
        south, north, west, east = (float(v) for v in item["boundingbox"])
        ref = item["osm_type"][0].upper() + str(int(item["osm_id"]))
    except (KeyError, TypeError, ValueError):
        return None
    names = item.get("namedetails") or {}
    default = names.get("name") or item.get("name") or ""
    name_en = names.get("name:en") or default or item.get("display_name") or ref
    name_he = names.get("name:he") or ""
    if name_he == name_en:
        name_he = ""
    native = next((n for n in (names.get("name:ar"), names.get("name:he"), default) if n and NON_LATIN.search(n)), "")
    return {"osm_ref": ref, "name_native": native, "name_en": name_en, "name_he": name_he, "type": _type_label(item),
            "parents": _parents(item, {name_en, name_he, default}),
            "point": point, "bbox": [west, south, east, north], "in_coverage": bool(box(west, south, east, north).intersects(grid_footprint()))}


def search(text: str) -> list[dict]:
    text = (text or "").strip()
    if not text:
        return []
    key = text.casefold()
    hit = _search_cache.get(key)
    if hit and time.monotonic() - hit[0] < SEARCH_TTL_S:
        return [dict(c) for c in hit[1]]
    out = _search_once(text)
    # Latin spellings often only match a point (a hill) while the village and its outline are tagged in
    # Arabic/Hebrew alone. With no outlined hit, retry with the native name of the best point.
    if not any(not c["point"] for c in out):
        native = next((c["name_native"] for c in out if c["point"] and c["name_native"]), "")
        if native and native.casefold() != key:
            seen = {c["osm_ref"] for c in out}
            out += [c for c in _search_once(native) if c["osm_ref"] not in seen]
    _search_cache[key] = (time.monotonic(), out)
    return [dict(c) for c in out]


def _search_once(text: str) -> list[dict]:
    data = _get("/search", {"q": text, "format": "jsonv2", "namedetails": 1, "addressdetails": 1, "limit": MAX_RESULTS,
                         "viewbox": grid_viewbox()})
    cands = [_candidate(i) for i in data] if isinstance(data, list) else []
    return [c for c in cands if c]


def simplify_geometry(geom: dict, tolerance: float | None = None) -> dict:
    """Simplify a Polygon/MultiPolygon GeoJSON geometry, keeping topology, within ``tolerance`` degrees.

    Country-sized outlines carry hundreds of thousands of vertices; ~1 pixel (10 m) accuracy is plenty.
    """
    tol = SIMPLIFY_TOLERANCE_DEG if tolerance is None else tolerance
    g = shape(geom)
    if not g.is_valid:
        g = g.buffer(0)
    out = g.simplify(tol, preserve_topology=True)
    if out.is_empty or out.geom_type not in ("Polygon", "MultiPolygon") or not out.is_valid:
        return mapping(g)               # never lose the place to simplification
    return mapping(out)


def land_mask_path() -> Path:
    """Land polygons built by ``scripts/build_land_mask.py``: ``LANDCOVER_LAND_MASK``, else ``<data>/land/land.parquet``."""
    env = os.environ.get("LANDCOVER_LAND_MASK")
    if env:
        return Path(env)
    root = local_dir("land")
    return (root if root is not None else Path("land")) / "land.parquet"


def clip_to_land(geom: dict) -> dict:
    """Cut sea out of an outline using the land mask (OSM land polygons).

    Does nothing when sea clipping is off (``LANDCOVER_CLIP_SEA=0``), when the mask file is absent, or
    when no land lies in the outline. Parts of the outline outside the mask's coverage are kept as they are.
    """
    if os.environ.get("LANDCOVER_CLIP_SEA", "1").strip().lower() in ("0", "false", "no", "off"):
        return geom
    mask = land_mask_path()
    if not mask.is_file():
        return geom
    try:
        import duckdb
        cover = box(*json.loads(mask.with_suffix(".json").read_text(encoding="utf-8"))["bbox"])
        area = shape(geom)
        if not area.is_valid:
            area = area.buffer(0)
        inside = area.intersection(cover)
        if inside.is_empty:
            return geom
        minx, miny, maxx, maxy = inside.bounds
        rows = duckdb.connect().execute(
            "SELECT wkb FROM read_parquet(?) WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?",
            [str(mask), minx, maxx, miny, maxy]).fetchall()
        if not rows:
            return geom
        land = shapely.from_wkb([bytes(r[0]) for r in rows])
        shapely.prepare(inside)
        land = [g for g in land if inside.intersects(g)]
        if not land:
            return geom
        kept = inside.intersection(unary_union(land))
        if kept.is_empty:
            return geom                  # nothing but sea: keep the outline rather than lose the place
        out = unary_union([kept, area.difference(cover)])
        polys = [g for g in getattr(out, "geoms", [out]) if g.geom_type == "Polygon" and not g.is_empty]
        if not polys:
            return geom
        return mapping(polys[0] if len(polys) == 1 else unary_union(polys))
    except Exception:                    # a broken mask must never break place search
        return geom


def boundary(osm_ref: str) -> dict:
    if not OSM_REF.match(osm_ref or ""):
        raise ValueError("bad OSM reference")
    if osm_ref[0] == "N":
        return _point_boundary(osm_ref)
    path = cache_dir() / f"{osm_ref}.geojson"
    land_path = cache_dir() / f"{osm_ref}.land.geojson"
    clipping = os.environ.get("LANDCOVER_CLIP_SEA", "1").strip().lower() not in ("0", "false", "no", "off") and land_mask_path().is_file()
    if clipping:
        try:
            cached = json.loads(land_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("type") == "Feature":
                return cached
        except (OSError, ValueError):
            pass
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("type") == "Feature":
            return _land_version(cached, land_path) if clipping else cached
    except (OSError, ValueError):
        pass                              # missing or unreadable: refetch
    data = _get("/lookup", {"osm_ids": osm_ref, "format": "geojson", "polygon_geojson": 1})
    for f in (data.get("features") or []) if isinstance(data, dict) else []:
        geom = f.get("geometry") or {}
        if geom.get("type") in ("Polygon", "MultiPolygon"):
            feature = {"type": "Feature", "properties": {"osm_ref": osm_ref}, "geometry": simplify_geometry(geom)}
            _write_cache(path, feature)
            return _land_version(feature, land_path) if clipping else feature
    raise LookupError("no outline for this place")


REVERSE_ZOOMS = (10, 8, 6)     # city, county/district, state: small -> large


def _names(item: dict) -> set[str]:
    vals = [item.get("name"), *(item.get("namedetails") or {}).values()]
    return {v.casefold() for v in vals if isinstance(v, str) and v}


def _bbox_area(item: dict) -> float:
    try:
        south, north, west, east = (float(v) for v in item["boundingbox"])
        return (north - south) * (east - west)
    except (KeyError, TypeError, ValueError):
        return 0.0


def _point_boundary(ref: str) -> dict:
    """A place OSM maps only as a point has no outline of its own: use the boundary around it.

    Looks at the boundaries that contain the point and takes the one with the place's own name; else the
    widest whose name contains it (Damascus -> Damascus Governorate, not its old-city municipality); else
    the smallest one. The result says
    which outline stood in for the point (``via_name``) and whether the name matched (``name_match``).
    """
    look = _get("/lookup", {"osm_ids": ref, "format": "jsonv2", "namedetails": 1})
    try:
        item = look[0]
        lat, lon = float(item["lat"]), float(item["lon"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise LookupError("no outline for this place")
    mine = _names(item)
    first, hits, seen = None, [], set()
    for zoom in REVERSE_ZOOMS:
        r = _get("/reverse", {"lat": lat, "lon": lon, "zoom": zoom, "format": "jsonv2", "namedetails": 1})
        if not isinstance(r, dict) or r.get("osm_type") != "relation" or r.get("osm_id") in seen:
            continue
        seen.add(r["osm_id"])
        first = first or r
        theirs = _names(r)
        if mine & theirs:
            hits.insert(0, r)                       # exact name: the place's own outline
        elif any(m in other for m in mine for other in theirs):
            hits.append(r)                          # partial name: "X" inside "X Governorate"
    exact = bool(hits) and bool(mine & _names(hits[0]))
    chosen = hits[0] if exact else max(hits, key=_bbox_area, default=None)   # partial: the widest one
    pick = chosen or first
    if not pick:
        raise LookupError("OpenStreetMap has only a point for this place, no outline. Draw the area around it instead.")
    feat = boundary("R" + str(int(pick["osm_id"])))
    via = (pick.get("namedetails") or {}).get("name:en") or pick.get("name") or pick.get("display_name") or ""
    return {**feat, "properties": {**feat.get("properties", {}), "osm_ref": ref, "via": "R" + str(int(pick["osm_id"])),
                                   "via_name": via, "name_match": chosen is not None}}


def _land_version(feature: dict, land_path: Path) -> dict:
    """The outline cut to land, cached beside the raw one (the raw outline stays the source of truth)."""
    clipped = {**feature, "geometry": simplify_geometry(clip_to_land(feature["geometry"]))}
    _write_cache(land_path, clipped)
    return clipped


def _write_cache(path: Path, feature: dict) -> None:
    """Best effort: a cache that can't be written must never fail the request."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(feature), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass
