"""Registered statistics polygons: one normalised WGS84 geometry per content hash, kept in the cache area.

The id is a hash of the normalised geometry, so registering the same polygon twice gives the same id and a
polygon outlives a server restart (the browser may still hold its id).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import shapely
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from landcover.paths import storage

_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _dir() -> Path:
    return storage().resolved_cache_root / "polygons"


def polygon_id(geom: BaseGeometry) -> str:
    """Content hash of the geometry, normalised so ring direction and start vertex do not change it."""
    canon = json.dumps(mapping(shapely.normalize(geom)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def register(geom: BaseGeometry, name: str) -> str:
    """Store ``geom`` (valid WGS84 Polygon/MultiPolygon) under its content id; return the id."""
    pid = polygon_id(geom)
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=f".{pid}.", suffix=".tmp")     # unique per call, so threads never share one
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"name": name, "geometry": mapping(geom)}, f)
        os.replace(tmp, d / f"{pid}.json")      # atomic: a reader never sees half a file
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return pid


def load(pid: str) -> dict:
    """``{"name", "geometry"}`` for a registered id. Raises ``LookupError`` for an unknown or malformed id."""
    if not isinstance(pid, str) or not _ID_RE.fullmatch(pid):
        raise LookupError("unknown polygon id")
    try:
        return json.loads((_dir() / f"{pid}.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):     # missing, or a file damaged beyond use
        raise LookupError("this polygon is no longer available; load it again") from None
