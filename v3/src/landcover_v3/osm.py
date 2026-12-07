"""OpenStreetMap input: pinned Geofabrik extracts and their per-tile building features.

``fetch_extracts`` downloads each configured region's dated ``.osm.pbf`` once and records its date, URL, size and
checksums next to it. ``tile_buildings`` clips the buildings of the extracts to each tile's footprint and caches
them per tile, so building labels never re-parse a country extract. Cache entries are keyed by the extracts'
identity (region, date, sha256) and the building rule, so changing either invalidates them.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import requests
import shapely
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree
from shapely.validation import make_valid

from .config import Config, Osm
from .grid import tile_footprint
from .paths import osm_extract_manifest_path, osm_extract_path, osm_features_path

log = logging.getLogger("landcover_v3.osm")

CHUNK = 1 << 20


class ExtractsNotFetched(RuntimeError):
    pass


@dataclass(frozen=True)
class Extract:
    """An extract as pinned by ``osm fetch``: what the label fingerprint depends on."""
    region: str
    date: str
    sha256: str


def extract_url(osm: Osm, region: str) -> str:
    name = region.rsplit("/", 1)[-1]
    return f"{osm.base_url}/{region}/{name}-{osm.date.replace('-', '')[2:]}.osm.pbf"


def _download(session, url: str, dest: Path) -> tuple[str, str, int]:
    """Stream ``url`` to ``dest``; returns (sha256, md5, size)."""
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0  # noqa: S324 (Geofabrik publishes md5 only)
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                sha.update(chunk)
                md5.update(chunk)
                size += len(chunk)
    return sha.hexdigest(), md5.hexdigest(), size


def _published_md5(session, url: str) -> str | None:
    r = session.get(url + ".md5", timeout=60)
    if r.status_code != 200 or not r.text.strip():
        return None
    return r.text.split()[0].lower()


def fetch_extracts(cfg: Config, session=requests) -> list[Extract]:
    """Download (once) and pin every configured extract; an already pinned extract is not downloaded again."""
    if not cfg.osm.regions:
        raise ValueError("no OSM regions configured (osm.regions)")
    out = []
    for region in cfg.osm.regions:
        pbf, manifest = osm_extract_path(region, cfg.osm.date), osm_extract_manifest_path(region, cfg.osm.date)
        if pbf.exists() and manifest.exists():
            log.info("%s: already pinned", region)
            out.append(_extract_of(manifest.read_json()))
            continue
        url = extract_url(cfg.osm, region)
        log.info("%s: downloading %s", region, url)
        with pbf.write() as staged:
            sha256, md5, size = _download(session, url, staged)
            expected = _published_md5(session, url)
            if expected is not None and expected != md5:
                raise RuntimeError(f"{url}: md5 {md5} does not match the published {expected}")
        info = {"region": region, "date": cfg.osm.date, "url": url, "size": size, "sha256": sha256,
                "md5": md5, "md5_verified": expected is not None}
        manifest.write_json(info, indent=2)
        out.append(_extract_of(info))
    return out


def _extract_of(manifest: dict) -> Extract:
    return Extract(manifest["region"], manifest["date"], manifest["sha256"])


def pinned_extracts(cfg: Config) -> list[Extract]:
    """The configured extracts as pinned by ``osm fetch``; raises if any is missing."""
    out = []
    for region in cfg.osm.regions:
        pbf, manifest = osm_extract_path(region, cfg.osm.date), osm_extract_manifest_path(region, cfg.osm.date)
        if not (pbf.exists() and manifest.exists()):
            raise ExtractsNotFetched(f"OSM extract {region} ({cfg.osm.date}) is not pinned; run `osm fetch`")
        out.append(_extract_of(manifest.read_json()))
    if not out:
        raise ExtractsNotFetched("no OSM regions configured (osm.regions)")
    return out


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def extracts_key(extracts: list[Extract]) -> str:
    return _digest([[e.region, e.date, e.sha256] for e in sorted(extracts, key=lambda e: e.region)])


def buildings_key(cfg: Config, extracts: list[Extract]) -> str:
    return _digest([extracts_key(extracts), sorted(cfg.labels.building.exclude_values)])


def _building_geometries(pbf: Path, exclude: set[str]):
    """Yield (WGS84 geometry) of every building area in the extract."""
    import osmium

    wkb = osmium.geom.WKBFactory()
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_areas(osmium.filter.KeyFilter("building"))
    for o in fp:
        if not o.is_area():
            continue
        value = o.tags.get("building")
        if value is None or value in exclude:
            continue
        try:
            geom = shapely.from_wkb(wkb.create_multipolygon(o))
        except Exception as e:  # noqa: BLE001  (broken geometry in OSM data)
            log.debug("skipping area %s: %s", o.id, e)
            continue
        if not geom.is_valid:
            geom = make_valid(geom)
        if not geom.is_empty:
            yield geom


def parse_buildings(pbf: Path, footprints: dict[str, BaseGeometry], exclude: set[str]) -> dict[str, list[BaseGeometry]]:
    """One pass over ``pbf``: its buildings, clipped to each footprint (WGS84)."""
    tiles = list(footprints)
    tree = STRtree([footprints[t] for t in tiles])
    out: dict[str, list[BaseGeometry]] = {t: [] for t in tiles}
    for geom in _building_geometries(pbf, exclude):
        for i in tree.query(geom, predicate="intersects"):
            clipped = geom.intersection(footprints[tiles[i]])
            if not clipped.is_empty:
                out[tiles[i]].append(clipped)
    return out


def ensure_building_features(cfg: Config, tiles: list[str], extracts: list[Extract] | None = None) -> None:
    """Parse the extracts once for every tile without a cache entry (none, if all are cached)."""
    extracts = extracts or pinned_extracts(cfg)
    key = buildings_key(cfg, extracts)
    missing = [t for t in tiles if not osm_features_path(t, "buildings", key).exists()]
    if not missing:
        return
    exclude = set(cfg.labels.building.exclude_values)
    found: dict[str, list[BaseGeometry]] = {t: [] for t in missing}
    footprints = {t: tile_footprint(t) for t in missing}
    for e in extracts:
        log.info("parsing %s for buildings of %d tile(s)", e.region, len(missing))
        with osm_extract_path(e.region, e.date).read() as pbf:
            for t, geoms in parse_buildings(pbf, footprints, exclude).items():
                found[t].extend(geoms)
    for t, geoms in found.items():
        osm_features_path(t, "buildings", key).write_json(
            {"key": key, "n": len(geoms), "wkb": [shapely.to_wkb(g, hex=True) for g in geoms]})


def tile_buildings(cfg: Config, tile: str, extracts: list[Extract] | None = None) -> list[BaseGeometry]:
    """The tile's building footprints (WGS84), from the cache (built on first use)."""
    extracts = extracts or pinned_extracts(cfg)
    ensure_building_features(cfg, [tile], extracts)
    data = osm_features_path(tile, "buildings", buildings_key(cfg, extracts)).read_json()
    return [shapely.from_wkb(h) for h in data["wkb"]]
