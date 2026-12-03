"""Building footprints from the ohsome API at a pinned snapshot, cached per snapshot, tile and tag filter.

A box that times out or returns too many features is quartered (up to ``max_depth`` times) and the
answers are stitched by OSM id, so a footprint crossing a box edge appears once. An unreachable API, a
truncated answer or an error answer raises :class:`OsmError`; nothing is cached then.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Callable

import requests

from .config import Config
from .paths import osm_cache_path

log = logging.getLogger("landcover_v3.osm")

Box = tuple[float, float, float, float]  # west, south, east, north (lon/lat)


class OsmError(RuntimeError):
    pass


class _TooBig(Exception):
    """This box is too slow or too dense for one request: split it."""


def key_of(filt: str) -> str:
    return hashlib.sha256(filt.encode()).hexdigest()[:8]


def filter_key(cfg: Config) -> str:
    return key_of(cfg.osm.building.ohsome_filter())


def split_box(box: Box, n: int) -> list[Box]:
    w, s, e, nn = box
    xs = [w + (e - w) * i / n for i in range(n + 1)]
    ys = [s + (nn - s) * i / n for i in range(n + 1)]
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(n) for i in range(n)]


def _feature_id(f: dict) -> str:
    fid = (f.get("properties") or {}).get("@osmId") or f.get("id")
    return str(fid) if fid is not None else json.dumps(f.get("geometry"), sort_keys=True)


def _query(cfg: Config, filt: str, tags: bool, box: Box, session, sleep: Callable[[float], None]) -> list[dict]:
    """One box, with retries. Raises _TooBig (split it) or OsmError."""
    o = cfg.osm
    data = {"bboxes": ",".join(f"{v:.6f}" for v in box), "time": o.snapshot,
            "filter": filt,
            # whole features, so one that crosses a box edge is identical in both boxes
            "clipGeometry": "false", **({"properties": "tags"} if tags else {})}
    last = "no attempt"
    for attempt in range(o.retries):
        if attempt:
            sleep(2 ** attempt)
        try:
            r = session.post(o.api_url, data=data, timeout=o.timeout_s)
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:  # incl. ConnectTimeout
            last = f"{type(e).__name__}: {e}"
            continue
        except requests.Timeout:  # read timeout: the server is working on too much
            raise _TooBig(f"timeout after {o.timeout_s}s")
        if r.status_code in (413, 504):
            raise _TooBig(f"HTTP {r.status_code}")
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            continue
        if r.status_code != 200:
            raise OsmError(f"ohsome rejected the request (HTTP {r.status_code}): {r.text[:300]}")
        try:
            body = r.json()
        except ValueError:
            last = "answer is not complete JSON (truncated?)"
            continue
        if not isinstance(body, dict) or body.get("type") != "FeatureCollection" \
                or not isinstance(body.get("features"), list):
            raise OsmError(f"unexpected ohsome answer: {str(body)[:300]}")
        if len(body["features"]) > o.max_features_per_box:
            raise _TooBig(f"{len(body['features'])} features")
        return body["features"]
    raise OsmError(f"ohsome unreachable or failing for box {box} after {o.retries} tries: {last}")


def _fetch_box(cfg: Config, filt: str, tags: bool, box: Box, depth: int, session, sleep, out: dict[str, dict]) -> None:
    try:
        feats = _query(cfg, filt, tags, box, session, sleep)
    except _TooBig as why:
        if depth >= cfg.osm.max_depth:
            raise OsmError(f"box {box} still too big for ohsome ({why}) after {depth} splits") from None
        log.info("box %s too big (%s): quartering", box, why)
        for sub in split_box(box, 2):
            _fetch_box(cfg, filt, tags, sub, depth + 1, session, sleep, out)
        return
    for f in feats:
        out.setdefault(_feature_id(f), f)


def fetch_features(cfg: Config, tile: str, bbox: Box, name: str, filt: str, session=None,
                   sleep: Callable[[float], None] = time.sleep, tags: bool = False) -> list[dict]:
    """GeoJSON features (lon/lat) matching ``filt`` for the tile at the configured snapshot; cached on first success."""
    ref = osm_cache_path(cfg.osm.snapshot, tile, key_of(filt), name)
    if ref.exists():
        log.info("%s: OSM %s cached (%s)", tile, name, cfg.osm.snapshot)
        return ref.read_json()["features"]
    session = session or requests.Session()
    found: dict[str, dict] = {}
    for box in split_box(bbox, cfg.osm.split):
        _fetch_box(cfg, filt, tags, box, 0, session, sleep, found)
    feats = list(found.values())
    log.info("%s: fetched %d OSM %s at %s", tile, len(feats), name, cfg.osm.snapshot)
    ref.write_json({"snapshot": cfg.osm.snapshot, "filter": filt, "bbox": list(bbox), "features": feats})
    return feats


def fetch_buildings(cfg: Config, tile: str, bbox: Box, session=None,
                    sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    return fetch_features(cfg, tile, bbox, "buildings", cfg.osm.building.ohsome_filter(), session, sleep)


def fetch_other_human_made(cfg: Config, tile: str, bbox: Box, session=None,
                           sleep: Callable[[float], None] = time.sleep) -> dict[str, list[dict]]:
    """{'roads', 'rail', 'areas'} feature lists; any failure raises OsmError before anything is used."""
    t = cfg.osm.other_human_made
    return {"roads": fetch_features(cfg, tile, bbox, "roads", t.roads_filter(), session, sleep, tags=True),
            "rail": fetch_features(cfg, tile, bbox, "rail", t.rail_filter(), session, sleep),
            "areas": fetch_features(cfg, tile, bbox, "areas", t.areas_filter(), session, sleep)}


def fetch_water(cfg: Config, tile: str, bbox: Box, session=None,
                sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Inland water polygons (lon/lat GeoJSON features); sea comes from the land polygons, not from OSM tags."""
    return fetch_features(cfg, tile, bbox, "water", cfg.osm.water.ohsome_filter(), session, sleep)


def fetch_agricultural(cfg: Config, tile: str, bbox: Box, session=None,
                       sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Farmland-type landuse polygons (lon/lat GeoJSON features, with their tags)."""
    return fetch_features(cfg, tile, bbox, "agricultural", cfg.osm.agricultural.ohsome_filter(), session, sleep, tags=True)
