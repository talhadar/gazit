"""Weak labels: pluggable sources (WorldCover, Esri) aligned to a tile's 10 m grid, mapped to
the project classes via config and consensus-filtered.

A source yields a raster of *original* codes on the tile grid (0 = no data). The combiner maps
each source through ``cfg.classes.<source name>`` (codes absent from the mapping, e.g. WorldCover 90,
Esri 4 and Esri 10, are excluded) and keeps only pixels where all sources agree.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
from scipy.ndimage import distance_transform_edt

from .config import Config
from .storage import Ref
from .paths import location, composite_path, hand_label_path, label_codes_path, label_path

log = logging.getLogger("landcover.labels")

WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{cell}_Map.tif")
# Impact Observatory / Esri 10 m LULC (nine-class), one file per UTM zone + latitude band (e.g. 36R),
# hosted on Microsoft Planetary Computer storage. Reads need a free anonymous SAS token, fetched below.
# Override with LANDCOVER_ESRI_URL (http(s) or local path template with {zone_band}, {year}, {next_year});
# an override is used as given (no token appended); it may also be an s3:// template.
ESRI_URL = ("https://ai4edataeuwest.blob.core.windows.net/io-lulc/nine-class/"
            "{zone_band}_{year}0101-{next_year}0101.tif")
ESRI_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/io-lulc-9-class"


def esri_sas_token() -> str:
    import requests
    r = requests.get(ESRI_TOKEN_URL, timeout=30)
    r.raise_for_status()
    return r.json()["token"]


@dataclass(frozen=True)
class Grid:
    transform: Affine
    crs: CRS
    shape: tuple[int, int]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        h, w = self.shape
        t = self.transform
        return (t.c, t.f + t.e * h, t.c + t.a * w, t.f)


def grid_from_raster(path: str | Path) -> Grid:
    with rasterio.open(path) as ds:
        return Grid(ds.transform, ds.crs, ds.shape)


def tile_grid(tile: str, year: int) -> Grid:
    """Native tile grid, taken from any existing composite of the tile."""
    for month in range(1, 13):
        p = composite_path(tile, year, month)
        if p.exists():
            with p.read() as local:
                return grid_from_raster(local)
    raise FileNotFoundError(f"no composite for {tile} {year}; run `composite` first (provides the tile grid)")


class LabelSource(Protocol):
    name: str

    def read(self, tile: str, year: int, grid: Grid) -> np.ndarray:
        """uint8 array of original codes on `grid`; 0 where the source has no data."""


@contextmanager
def _open_raster(url: str):
    """Open a raster by URL; ``s3://`` locations go through the storage layer (credentials + cache)."""
    if url.startswith("s3://"):
        with location(url).read() as p, rasterio.open(p) as src:
            yield src
    else:
        with rasterio.open(url) as src:
            yield src


def read_aligned(urls: list[str], grid: Grid) -> np.ndarray:
    """Nearest-neighbour resample categorical rasters onto the grid; later files only fill gaps."""
    out = np.zeros(grid.shape, dtype=np.uint8)
    for url in urls:
        with _open_raster(url) as src:
            tmp = np.zeros(grid.shape, dtype=np.uint8)
            reproject(rasterio.band(src, 1), tmp, dst_transform=grid.transform, dst_crs=grid.crs,
                      resampling=Resampling.nearest, src_nodata=0 if src.nodata is None else src.nodata, dst_nodata=0)
        np.copyto(out, tmp, where=(out == 0) & (tmp != 0))
    return out


def worldcover_cells(bounds_wgs84: tuple[float, float, float, float]) -> list[str]:
    """3x3 degree WorldCover cell ids (SW corner) intersecting a lon/lat box."""
    w, s, e, n = bounds_wgs84
    cells = []
    for lat in range(math.floor(s / 3) * 3, math.ceil(n / 3) * 3, 3):
        for lon in range(math.floor(w / 3) * 3, math.ceil(e / 3) * 3, 3):
            cells.append(f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}")
    return cells


class WorldCoverSource:
    name = "worldcover"

    def read(self, tile: str, year: int, grid: Grid) -> np.ndarray:
        bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
        urls = [WORLDCOVER_URL.format(cell=c) for c in worldcover_cells(bounds)]
        return read_aligned(urls, grid)


class EsriSource:
    name = "esri"

    def read(self, tile: str, year: int, grid: Grid) -> np.ndarray:
        override = os.environ.get("LANDCOVER_ESRI_URL")
        url = (override or ESRI_URL).format(zone_band=tile[:3], year=year, next_year=year + 1)
        if not override:
            url += "?" + esri_sas_token()
        return read_aligned([url], grid)


SOURCES: dict[str, Callable[[], LabelSource]] = {"worldcover": WorldCoverSource, "esri": EsriSource}


def source_mapping(cfg: Config, name: str) -> dict[int, int]:
    """original code -> class id, from the config mapping for this source."""
    by_name = {v: k for k, v in cfg.classes.names.items()}
    raw = getattr(cfg.classes, name)
    return {code: by_name[cls] for cls, codes in raw.items() for code in codes}


def map_codes(codes: np.ndarray, mapping: dict[int, int], excluded: int) -> np.ndarray:
    """Vectorised remap; unmapped codes (and 0 = no data) become `excluded`."""
    lut = np.full(256, excluded, dtype=np.uint8)
    for code, cls in mapping.items():
        lut[code] = cls
    return lut[codes]


def combine(codes: dict[str, np.ndarray], cfg: Config) -> np.ndarray:
    """Consensus class raster: class id where every source maps to the same class, else nodata."""
    nodata = cfg.classes.nodata
    mapped = [map_codes(c, source_mapping(cfg, name), nodata) for name, c in codes.items()]
    label = mapped[0].copy()
    for m in mapped[1:]:
        label[m != label] = nodata
    return label


def load_hand_polygons(path: "Path | str", cfg: Config) -> list[tuple[dict, int, int]]:
    """(WGS84 geometry, hand id, class id) per feature of a GeoJSON file; validated."""
    by_name = {v: k for k, v in cfg.classes.names.items()}
    feats = json.loads(location(path).read_text()).get("features", [])
    out, seen = [], set()
    for i, f in enumerate(feats):
        props = f.get("properties") or {}
        hid, kind = props.get("id"), props.get("kind")
        if not isinstance(hid, int) or isinstance(hid, bool) or hid <= 0:
            raise ValueError(f"{path}: feature {i} needs a positive integer 'id', got {hid!r}")
        if hid in seen:
            raise ValueError(f"{path}: duplicate hand-label id {hid}")
        if kind not in cfg.hand_labels.kinds:
            raise ValueError(f"{path}: feature id={hid} has kind {kind!r}; allowed {sorted(cfg.hand_labels.kinds)}")
        seen.add(hid)
        out.append((f["geometry"], hid, by_name[cfg.hand_labels.kinds[kind]]))
    return out


def rasterize_hand_labels(polys: list[tuple[dict, int, int]], grid: Grid, nodata: int) -> tuple[np.ndarray, np.ndarray]:
    """(hand id int32, hand class uint8) on the grid; 0 / nodata where no polygon. Later polygons win."""
    ids = np.zeros(grid.shape, np.int32)
    cls = np.full(grid.shape, nodata, np.uint8)
    if not polys:
        return ids, cls
    geoms = [transform_geom("EPSG:4326", grid.crs, g) for g, _, _ in polys]
    kw = dict(out_shape=grid.shape, transform=grid.transform)
    ids = rasterize([(g, hid) for g, (_, hid, _) in zip(geoms, polys)], fill=0, dtype="int32", **kw)
    cls = rasterize([(g, c) for g, (_, _, c) in zip(geoms, polys)], fill=nodata, dtype="uint8", **kw)
    return ids, cls


def apply_hand_labels(label: np.ndarray, hand_class: np.ndarray, nodata: int) -> np.ndarray:
    """Hand-labelled pixels override the consensus label (including pixels where sources disagreed)."""
    return np.where(hand_class != nodata, hand_class, label).astype(label.dtype)


def exclude_context_trees(label: np.ndarray, codes: dict[str, np.ndarray], protected: np.ndarray,
                          cfg: Config, pixel_m: float) -> np.ndarray:
    """Set to nodata the "other" tree pixels within radius_m of cropland / built-up.

    Prevents the model from learning orchard = other. Hand-labelled pixels are never touched.
    """
    ac, nodata = cfg.agri_context, cfg.classes.nodata
    if ac.radius_m <= 0:
        return label
    by_name = {v: k for k, v in cfg.classes.names.items()}
    tree = np.zeros(label.shape, bool)
    for name, tree_codes in ac.tree_codes.items():
        if name in codes:
            tree |= np.isin(codes[name], tree_codes)
    tree &= (label == by_name["other"]) & ~protected
    ctx = np.isin(label, [by_name[c] for c in ac.context_classes])
    if not tree.any() or not ctx.any():
        return label
    near = tree & (distance_transform_edt(~ctx) * pixel_m <= ac.radius_m)
    out = label.copy()
    out[near] = nodata
    return out


def _file_digest(loc: "Path | str") -> str:
    with location(loc).read() as p:
        return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs_hash(cfg: Config, hand_file: "Path | str | None") -> str:
    """Fingerprint of everything besides the base sources that shapes the label raster."""
    payload = {"classes": cfg.classes.model_dump(mode="json"),
               "hand_labels": cfg.hand_labels.model_dump(mode="json"),
               "agri_context": cfg.agri_context.model_dump(mode="json"),
               "hand_file": _file_digest(hand_file) if hand_file else None}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _write(ref: Ref, arr: np.ndarray, grid: Grid, nodata: int | None, names: list[str],
           dtype: str = "uint8", tags: dict | None = None) -> None:
    arr = arr[None] if arr.ndim == 2 else arr
    with ref.write() as tmp:
        with rasterio.open(tmp, "w", driver="COG", dtype=dtype, count=arr.shape[0], height=grid.shape[0],
                           width=grid.shape[1], crs=grid.crs, transform=grid.transform, nodata=nodata,
                           compress="DEFLATE", blocksize=512, overview_resampling="nearest") as dst:
            dst.write(arr)
            for i, n in enumerate(names, 1):
                dst.set_band_description(i, n)
            if tags:
                dst.update_tags(**tags)


def _stored_hash(ref: Ref) -> str | None:
    with ref.read() as p, rasterio.open(p) as ds:
        return ds.tags().get("inputs_hash")


def build_labels(tile: str, year: int, cfg: Config, sources: list[LabelSource] | None = None,
                 grid: Grid | None = None, force: bool = False) -> Ref:
    """Write the per-tile label raster, original-codes stack and hand-label id raster.

    Pipeline: consensus of the sources -> hand-label override -> context-tree exclusion.
    Idempotent; rebuilt when the hand-label file or label settings change (or with ``force``).
    """
    out, codes_out, hand_out = label_path(tile, year), label_codes_path(tile, year), hand_label_path(tile, year)
    hand_file = cfg.hand_labels.path
    if hand_file is not None and not location(hand_file).exists():
        raise FileNotFoundError(f"hand_labels.path {hand_file} does not exist")
    fp = inputs_hash(cfg, hand_file)
    if not force and out.exists() and codes_out.exists() and hand_out.exists() and _stored_hash(out) == fp:
        log.info("%s: labels exist, skipping", tile)
        return out
    grid = grid or tile_grid(tile, year)
    sources = sources or [SOURCES[n]() for n in ("worldcover", "esri")]
    if codes_out.exists() and not force:  # base sources unchanged: reuse the fetched codes
        with codes_out.read() as cp, rasterio.open(cp) as ds:
            codes = {src.name: ds.read(i) for i, src in enumerate(sources, 1)} if ds.count == len(sources) else None
    else:
        codes = None
    codes = codes or {s.name: s.read(tile, year, grid) for s in sources}
    nodata = cfg.classes.nodata
    label = combine(codes, cfg)
    hand_ids, hand_class = np.zeros(grid.shape, np.int32), np.full(grid.shape, nodata, np.uint8)
    if hand_file is not None:
        polys = load_hand_polygons(hand_file, cfg)
        hand_ids, hand_class = rasterize_hand_labels(polys, grid, nodata)
        label = apply_hand_labels(label, hand_class, nodata)
        log.info("%s: %d hand-labelled pixels from %d polygons", tile, int((hand_ids > 0).sum()), len(polys))
    before = int((label != nodata).sum())
    label = exclude_context_trees(label, codes, hand_ids > 0, cfg, abs(grid.transform.a))
    log.info("%s: context-tree exclusion removed %d pixels", tile, before - int((label != nodata).sum()))
    _write(codes_out, np.stack(list(codes.values())), grid, 0, [f"{n}_code" for n in codes])
    _write(hand_out, hand_ids, grid, 0, ["hand_label_id"], dtype="int32")
    _write(out, label, grid, nodata, ["class"], tags={"inputs_hash": fp})
    kept = label != nodata
    log.info("%s: %.1f%% pixels labelled; per class %s", tile, 100 * kept.mean(),
             {cfg.classes.names[c]: int((label == c).sum()) for c in cfg.classes.names})
    return out
