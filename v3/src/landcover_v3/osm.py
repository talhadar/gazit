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

from .config import AgriculturalRule, Config, Osm, OtherHumanMadeRule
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


# --- other_human_made: buffered lines and tagged areas -------------------------------------------------------------

def other_key(cfg: Config, extracts: list[Extract]) -> str:
    return _digest([extracts_key(extracts), cfg.labels.other_human_made.parse_key()])


def tags_match(tags, spec: dict[str, list[str]]) -> bool:
    """True if any ``key`` of ``spec`` is present in ``tags`` with one of its values (``*`` = any value)."""
    for k, values in spec.items():
        v = tags.get(k)
        if v is not None and ("*" in values or v in values):
            return True
    return False


def line_width(tags, rule: OtherHumanMadeRule) -> float | None:
    """Full width in metres of a way's buffer, or None if it is not a labelled line."""
    if tags_match(tags, rule.exclude_tags):
        return None
    if rule.skip_tunnels and tags.get("tunnel", "no") != "no":
        return None
    widths = [rule.line_widths_m.get(f"{k}={tags.get(k)}") for k in {key.split("=")[0] for key in rule.line_widths_m}]
    widths = [w for w in widths if w]
    return max(widths) if widths else None


def _other_geometries(pbf: Path, rule: OtherHumanMadeRule):
    """Yield ("area", geom, None) and ("line", geom, width_m) in WGS84 for every matching feature."""
    import osmium

    wkb = osmium.geom.WKBFactory()
    keys = {*rule.area_tags, *rule.exclude_tags}
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_areas(osmium.filter.KeyFilter(*keys))
    for o in fp:
        try:
            if o.is_area():
                if tags_match(o.tags, rule.exclude_tags) or not tags_match(o.tags, rule.area_tags):
                    continue
                geom = shapely.from_wkb(wkb.create_multipolygon(o))
                if not geom.is_valid:
                    geom = make_valid(geom)
                kind, width = "area", None
            elif o.is_way() and len(o.tags):
                width = line_width(o.tags, rule)
                if width is None:
                    continue
                geom, kind = shapely.from_wkb(wkb.create_linestring(o)), "line"
            else:
                continue
        except Exception as e:  # noqa: BLE001  (broken geometry in OSM data)
            log.debug("skipping %s: %s", o.id, e)
            continue
        if not geom.is_empty:
            yield kind, geom, width


def parse_other_human_made(pbf: Path, footprints: dict[str, BaseGeometry], rule: OtherHumanMadeRule):
    """One pass over ``pbf``: per tile, (areas, [(width_m, line)]) clipped to the footprint (WGS84)."""
    tiles = list(footprints)
    tree = STRtree([footprints[t] for t in tiles])
    out = {t: ([], []) for t in tiles}
    for kind, geom, width in _other_geometries(pbf, rule):
        for i in tree.query(geom, predicate="intersects"):
            clipped = geom.intersection(footprints[tiles[i]])
            if clipped.is_empty or (kind == "line" and clipped.length == 0):
                continue
            if kind == "area":
                out[tiles[i]][0].append(clipped)
            else:
                out[tiles[i]][1].append((width, clipped))
    return out


def ensure_other_features(cfg: Config, tiles: list[str], extracts: list[Extract] | None = None) -> None:
    """Parse the extracts once for every tile without an other_human_made cache entry."""
    extracts = extracts or pinned_extracts(cfg)
    key = other_key(cfg, extracts)
    missing = [t for t in tiles if not osm_features_path(t, "other_human_made", key).exists()]
    if not missing:
        return
    rule = cfg.labels.other_human_made
    found = {t: ([], []) for t in missing}
    footprints = {t: tile_footprint(t) for t in missing}
    for e in extracts:
        log.info("parsing %s for other_human_made of %d tile(s)", e.region, len(missing))
        with osm_extract_path(e.region, e.date).read() as pbf:
            for t, (areas, lines) in parse_other_human_made(pbf, footprints, rule).items():
                found[t][0].extend(areas)
                found[t][1].extend(lines)
    for t, (areas, lines) in found.items():
        osm_features_path(t, "other_human_made", key).write_json(
            {"key": key, "areas": [shapely.to_wkb(g, hex=True) for g in areas],
             "lines": [[w, shapely.to_wkb(g, hex=True)] for w, g in lines]})


def tile_other_human_made(cfg: Config, tile: str, extracts: list[Extract] | None = None):
    """The tile's (areas, [(width_m, line)]) in WGS84, from the cache (built on first use)."""
    extracts = extracts or pinned_extracts(cfg)
    ensure_other_features(cfg, [tile], extracts)
    data = osm_features_path(tile, "other_human_made", other_key(cfg, extracts)).read_json()
    return ([shapely.from_wkb(h) for h in data["areas"]],
            [(w, shapely.from_wkb(h)) for w, h in data["lines"]])


# --- agricultural: tagged areas ------------------------------------------------------------------------------------

def agricultural_key(cfg: Config, extracts: list[Extract]) -> str:
    return _digest([extracts_key(extracts), cfg.labels.agricultural.parse_key()])


def _agricultural_geometries(pbf: Path, rule: AgriculturalRule):
    """Yield the WGS84 geometry of every area carrying one of the rule's tag values."""
    import osmium

    wkb = osmium.geom.WKBFactory()
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_areas(osmium.filter.KeyFilter(*rule.tags))
    for o in fp:
        if not o.is_area() or not tags_match(o.tags, rule.tags):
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


def parse_agricultural(pbf: Path, footprints: dict[str, BaseGeometry], rule: AgriculturalRule) -> dict[str, list[BaseGeometry]]:
    """One pass over ``pbf``: its agricultural areas, clipped to each footprint (WGS84)."""
    tiles = list(footprints)
    tree = STRtree([footprints[t] for t in tiles])
    out: dict[str, list[BaseGeometry]] = {t: [] for t in tiles}
    for geom in _agricultural_geometries(pbf, rule):
        for i in tree.query(geom, predicate="intersects"):
            clipped = geom.intersection(footprints[tiles[i]])
            if not clipped.is_empty:
                out[tiles[i]].append(clipped)
    return out


def ensure_agricultural_features(cfg: Config, tiles: list[str], extracts: list[Extract] | None = None) -> None:
    """Parse the extracts once for every tile without an agricultural cache entry."""
    extracts = extracts or pinned_extracts(cfg)
    key = agricultural_key(cfg, extracts)
    missing = [t for t in tiles if not osm_features_path(t, "agricultural", key).exists()]
    if not missing:
        return
    found: dict[str, list[BaseGeometry]] = {t: [] for t in missing}
    footprints = {t: tile_footprint(t) for t in missing}
    for e in extracts:
        log.info("parsing %s for agricultural areas of %d tile(s)", e.region, len(missing))
        with osm_extract_path(e.region, e.date).read() as pbf:
            for t, geoms in parse_agricultural(pbf, footprints, cfg.labels.agricultural).items():
                found[t].extend(geoms)
    for t, geoms in found.items():
        osm_features_path(t, "agricultural", key).write_json(
            {"key": key, "n": len(geoms), "wkb": [shapely.to_wkb(g, hex=True) for g in geoms]})


def tile_agricultural(cfg: Config, tile: str, extracts: list[Extract] | None = None) -> list[BaseGeometry]:
    """The tile's agricultural areas (WGS84), from the cache (built on first use)."""
    extracts = extracts or pinned_extracts(cfg)
    ensure_agricultural_features(cfg, [tile], extracts)
    data = osm_features_path(tile, "agricultural", agricultural_key(cfg, extracts)).read_json()
    return [shapely.from_wkb(h) for h in data["wkb"]]
