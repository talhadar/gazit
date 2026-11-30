"""CDSE STAC catalogue search -> normalized per tile-year scene table."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from .paths import scene_table_path

log = logging.getLogger("landcover.search")

STAC_URL = "https://stac.dataspace.copernicus.eu/v1"
COLLECTION = "sentinel-2-l2a"
# STAC asset key -> short band name
ASSETS = {"B02_10m": "B02", "B03_10m": "B03", "B04_10m": "B04", "B08_10m": "B08",
          "B11_20m": "B11", "SCL_20m": "SCL"}


@dataclass(frozen=True)
class Scene:
    tile: str
    datetime: str            # ISO-8601 UTC sensing time
    product_id: str
    processing_baseline: str  # e.g. "05.00"
    cloud_cover: float | None
    relative_orbit: int | None
    assets: dict[str, str]    # band -> s3:// href


def normalize_item(item: dict[str, Any]) -> Scene:
    p = item["properties"]
    assets = {}
    for key, band in ASSETS.items():
        if key not in item["assets"]:
            raise ValueError(f"{item['id']}: missing asset {key}")
        assets[band] = item["assets"][key]["href"]
    return Scene(
        tile=p["grid:code"].removeprefix("MGRS-"),
        datetime=p["datetime"],
        product_id=item["id"],
        processing_baseline=p["processing:version"],
        cloud_cover=p.get("eo:cloud_cover"),
        relative_orbit=p.get("sat:relative_orbit"),
        assets=assets,
    )


def sort_scenes(scenes: list[Scene]) -> list[Scene]:
    """Order by sensing time; product id breaks ties so same-date entries stay deterministic."""
    return sorted(scenes, key=lambda s: (s.datetime, s.product_id))


def _fetch_items(tile: str, year: int, session: requests.Session, stac_url: str) -> Iterator[dict]:
    method: str = "POST"
    url: str | None = f"{stac_url}/search"
    body: dict[str, Any] | None = {
        "collections": [COLLECTION],
        "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        "limit": 100,
        "filter-lang": "cql2-json",
        "filter": {"op": "=", "args": [{"property": "grid:code"}, f"MGRS-{tile}"]},
    }
    while url:
        r = session.request(method, url, json=body if method == "POST" else None, timeout=60)
        r.raise_for_status()
        page = r.json()
        yield from page["features"]
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            return
        url, method = nxt["href"], nxt.get("method", "GET").upper()
        body = nxt.get("body") or body  # POST next links may carry the body (e.g. a token)


def search_scenes(tile: str, year: int, session: requests.Session | None = None,
                  stac_url: str = STAC_URL) -> list[Scene]:
    session = session or requests.Session()
    scenes = [normalize_item(i) for i in _fetch_items(tile, year, session, stac_url)]
    # a product can appear twice if paging overlaps; keep one per product id
    unique = {s.product_id: s for s in scenes}
    return sort_scenes(list(unique.values()))


def save_scene_table(scenes: list[Scene], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(s) for s in scenes], indent=1))
    tmp.replace(path)


def load_scene_table(path: Path) -> list[Scene]:
    return [Scene(**row) for row in json.loads(path.read_text())]


def get_scene_table(tile: str, year: int, force: bool = False,
                    searcher: Callable[[str, int], list[Scene]] = search_scenes) -> list[Scene]:
    """Return the cached scene table, querying the catalogue only if absent (or force)."""
    path = scene_table_path(tile, year)
    if path.exists() and not force:
        log.info("%s %d: using cached scene table (%s)", tile, year, path)
        return load_scene_table(path)
    scenes = searcher(tile, year)
    save_scene_table(scenes, path)
    log.info("%s %d: %d scenes saved to %s", tile, year, len(scenes), path)
    return scenes
