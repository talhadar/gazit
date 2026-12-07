"""Static per-tile label rasters from OSM.

This slice labels buildings, other_human_made, agricultural and 'other'. Band 1 holds the class: ``BUILDING`` where the building
coverage of the pixel is at least its ``min_coverage``; else ``OTHER_HUMAN_MADE`` where the coverage of buffered
roads/rail/runways and tagged areas is at least its ``min_coverage`` (building wins on overlap); else ``AGRICULTURAL``
where the coverage of agricultural areas is at least its ``min_coverage``; else ``OTHER`` where the coverage of
positive natural/semi-natural areas (minus wetland/beach/salt-flat areas, and zero within ``clearance_m`` of any
building, other_human_made or agricultural area) is at least its ``min_coverage``; else ``PARTIAL`` where any coverage is above 0 (mixed pixel: not trained, but still scored by argmax); ``UNLABELLED`` everywhere
else (not trained, not scored). Bands 2, 3, 4 and 6 are the building, other_human_made, agricultural and other coverage in percent, measured
on a ``supersample`` x ``supersample`` grid per pixel. The label fingerprint covers the rules
and the identity (region, date, sha256) of the OSM extracts.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.strtree import STRtree

from .config import AgriculturalRule, BuildingRule, Config, OtherHumanMadeRule, OtherRule
from .osm import (Extract, _digest, extracts_key, pinned_extracts, tile_agricultural, tile_buildings,
                  tile_other_human_made, tile_other_natural, tile_water)
from .grid import tile_epsg
from .paths import composite_path, label_meta_path, label_path, label_preview_path

log = logging.getLogger("landcover_v3.labels")

WATER = 0              # only ever produced by the monthly overlay (water.py), never by the static raster
AGRICULTURAL = 1
BUILDING = 2
OTHER_HUMAN_MADE = 3
OTHER = 4
PARTIAL = 254
UNLABELLED = 255
SCHEMA = 5
STRIP_ROWS = 256       # output rows processed at a time (STRIP_ROWS * supersample * width bytes of mask)


def label_fingerprint(cfg: Config, extracts: list[Extract] | None = None) -> str:
    """Changes with any label rule and with the date or checksum of any OSM extract."""
    extracts = extracts or pinned_extracts(cfg)
    return _digest({"schema": SCHEMA, "building": cfg.labels.building.model_dump(mode="json"),
                    "other_human_made": cfg.labels.other_human_made.model_dump(mode="json"),
                    "agricultural": cfg.labels.agricultural.model_dump(mode="json"),
                    "other": cfg.labels.other.model_dump(mode="json"),
                    "water": cfg.labels.water.model_dump(mode="json"),
                    "extracts": extracts_key(extracts)})


def classify(building: np.ndarray, other: np.ndarray, agri: np.ndarray, building_rule: BuildingRule,
             other_rule: OtherHumanMadeRule, agri_rule: AgriculturalRule, natural: np.ndarray | None = None,
             natural_rule: OtherRule | None = None) -> np.ndarray:
    """Coverage fractions (0..1) -> label codes; precedence building > other_human_made > agricultural > other > partial."""
    out = np.full(building.shape, UNLABELLED, np.uint8)
    out[(building > 0) | (other > 0) | (agri > 0)] = PARTIAL
    if natural is not None:
        out[natural > 0] = PARTIAL
        out[natural >= natural_rule.min_coverage] = OTHER
    out[agri >= agri_rule.min_coverage] = AGRICULTURAL
    out[other >= other_rule.min_coverage] = OTHER_HUMAN_MADE
    out[building >= building_rule.min_coverage] = BUILDING
    return out


def strip_coverage(geoms: list, tree: STRtree | None, transform: Affine, row0: int, rows: int, width: int,
                   supersample: int, erase: tuple[list, STRtree | None] | None = None) -> np.ndarray:
    """Coverage fraction of ``rows`` x ``width`` pixels starting at ``row0``; ``geoms`` are in the tile's CRS.
    Sub-pixels covered by any ``erase`` geometry do not count."""
    if tree is None:
        return np.zeros((rows, width), np.float32)
    s = supersample
    sub = transform @ Affine.scale(1 / s) @ Affine.translation(0, row0 * s)
    top, bottom = transform.f + transform.e * row0, transform.f + transform.e * (row0 + rows)
    box = shapely.box(transform.c, min(top, bottom), transform.c + transform.a * width, max(top, bottom))
    hits = tree.query(box, predicate="intersects")
    if len(hits) == 0:
        return np.zeros((rows, width), np.float32)
    mask = rasterize(((geoms[i], 1) for i in hits), out_shape=(rows * s, width * s), transform=sub,
                     fill=0, dtype=np.uint8)
    if erase is not None and erase[1] is not None:
        egeoms, etree = erase
        ehits = etree.query(box, predicate="intersects")
        if len(ehits):
            mask[rasterize(((egeoms[i], 1) for i in ehits), out_shape=mask.shape, transform=sub, fill=0,
                           dtype=np.uint8) > 0] = 0
    return mask.reshape(rows, s, width, s).mean(axis=(1, 3), dtype=np.float32)


@dataclass(frozen=True)
class LabelResult:
    tile: str
    fingerprint: str
    skipped: bool          # an up-to-date raster already existed
    building_px: int = 0
    partial_px: int = 0
    other_px: int = 0
    agricultural_px: int = 0
    other_class_px: int = 0
    water_px: int = 0      # pixels OSM calls water (static, before the monthly SCL overlay)


def tile_grid(tile: str, cfg: Config) -> tuple[Affine, object, tuple[int, int]]:
    """(transform, crs, (height, width)) of the tile's 10 m grid, taken from its first available composite."""
    for y, m in cfg.window.months():
        ref = composite_path(tile, y, m)
        if ref.exists():
            with ref.read() as p, rasterio.open(p) as ds:
                return ds.transform, ds.crs, ds.shape
    raise FileNotFoundError(f"no composite for {tile} in the window: build one first (it provides the tile grid)")


def build_tile_labels(cfg: Config, tile: str, force: bool = False) -> LabelResult:
    """Write the tile's label raster, meta and preview; a no-op if they exist for the current fingerprint."""
    extracts = pinned_extracts(cfg)
    fp = label_fingerprint(cfg, extracts)
    meta_ref, out_ref = label_meta_path(tile), label_path(tile)
    if not force and out_ref.exists() and meta_ref.exists() and meta_ref.read_json().get("fingerprint") == fp:
        return LabelResult(tile, fp, skipped=True)

    transform, crs, (h, w) = tile_grid(tile, cfg)
    to_crs = Transformer.from_crs(4326, tile_epsg(tile), always_xy=True).transform

    def project(g):
        return shapely.transform(g, lambda c: np.column_stack(to_crs(c[:, 0], c[:, 1])))

    geoms = [project(g) for g in tile_buildings(cfg, tile, extracts)]
    tree = STRtree(geoms) if geoms else None
    rule, orule = cfg.labels.building, cfg.labels.other_human_made
    areas, lines = tile_other_human_made(cfg, tile, extracts)
    arule = cfg.labels.agricultural
    ageoms = [project(g) for g in tile_agricultural(cfg, tile, extracts)]
    atree = STRtree(ageoms) if ageoms else None
    ogeoms = [project(g) for g in areas] + [project(g).buffer(wd / 2, cap_style="flat") for wd, g in lines]
    otree = STRtree(ogeoms) if ogeoms else None
    nrule = cfg.labels.other
    natural, excluded = tile_other_natural(cfg, tile, extracts)
    ngeoms = [project(g) for g in natural]
    ntree = STRtree(ngeoms) if ngeoms else None
    xgeoms = [project(g) for g in excluded]
    xtree = STRtree(xgeoms) if xgeoms else None
    # clearance: 'other' is dropped for pixels touched by this much of a positive class's surroundings
    cgeoms = [*geoms, *ogeoms, *ageoms] if ntree else []      # only needed where there is any 'other'
    cgeoms = [g.buffer(nrule.clearance_m, quad_segs=4) for g in cgeoms] if nrule.clearance_m > 0 else cgeoms
    ctree = STRtree(cgeoms) if cgeoms else None
    wrule = cfg.labels.water
    water_areas, sea = tile_water(cfg, tile, extracts)
    wgeoms = [project(g) for g in [*water_areas, *sea]]
    wtree = STRtree(wgeoms) if wgeoms else None
    n_build = n_part = n_other = n_agri = n_water = n_nat = 0
    profile = dict(driver="GTiff", height=h, width=w, count=6, dtype="uint8", crs=crs, transform=transform,
                   nodata=UNLABELLED, tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with out_ref.write() as staged, rasterio.open(staged, "w", **profile) as dst:
        dst.set_band_description(1, "label")
        dst.set_band_description(2, "building_coverage_pct")
        dst.set_band_description(3, "other_human_made_coverage_pct")
        dst.set_band_description(4, "agricultural_coverage_pct")
        dst.set_band_description(5, "osm_water_coverage_pct")
        dst.set_band_description(6, "other_coverage_pct")
        dst.update_tags(fingerprint=fp, schema=str(SCHEMA))
        for row0 in range(0, h, STRIP_ROWS):
            rows = min(STRIP_ROWS, h - row0)
            cov = strip_coverage(geoms, tree, transform, row0, rows, w, rule.supersample)
            ocov = strip_coverage(ogeoms, otree, transform, row0, rows, w, orule.supersample)
            acov = strip_coverage(ageoms, atree, transform, row0, rows, w, arule.supersample)
            wcov = strip_coverage(wgeoms, wtree, transform, row0, rows, w, wrule.supersample)
            n_water += int((wcov >= wrule.min_coverage).sum())
            ncov = strip_coverage(ngeoms, ntree, transform, row0, rows, w, nrule.supersample, erase=(xgeoms, xtree))
            if ntree is not None:
                ncov[strip_coverage(cgeoms, ctree, transform, row0, rows, w, nrule.supersample) > 0] = 0
            lab = classify(cov, ocov, acov, rule, orule, arule, ncov, nrule)
            n_nat += int((lab == OTHER).sum())
            n_agri += int((lab == AGRICULTURAL).sum())
            n_build += int((lab == BUILDING).sum())
            n_other += int((lab == OTHER_HUMAN_MADE).sum())
            n_part += int((lab == PARTIAL).sum())
            win = Window(0, row0, w, rows)
            dst.write(lab, 1, window=win)
            dst.write(np.rint(cov * 100).astype(np.uint8), 2, window=win)
            dst.write(np.rint(ocov * 100).astype(np.uint8), 3, window=win)
            dst.write(np.rint(acov * 100).astype(np.uint8), 4, window=win)
            dst.write(np.rint(wcov * 100).astype(np.uint8), 5, window=win)
            dst.write(np.rint(ncov * 100).astype(np.uint8), 6, window=win)
    meta_ref.write_json({"tile": tile, "fingerprint": fp, "building_px": n_build, "partial_px": n_part,
                         "other_human_made_px": n_other, "agricultural_px": n_agri, "other_class_px": n_nat,
                         "osm_water_px": n_water, "n_water_areas": len(water_areas), "n_sea_polygons": len(sea),
                         "n_agricultural_areas": len(ageoms), "n_other_areas_natural": len(ngeoms), "n_footprints": len(geoms),
                         "n_other_areas": len(areas), "n_other_lines": len(lines), "shape": [h, w],
                         "osm": [{"region": e.region, "date": e.date, "sha256": e.sha256} for e in extracts],
                         "rule": rule.model_dump(mode="json"),
                         "other_human_made_rule": orule.model_dump(mode="json"),
                         "agricultural_rule": arule.model_dump(mode="json"),
                         "other_rule": nrule.model_dump(mode="json"),
                         "water_rule": wrule.model_dump(mode="json")}, indent=2)
    write_preview(cfg, tile)
    log.info("%s: %d building px, %d partial px, %d other_human_made px, %d agricultural px, %d other px, %d footprints",
             tile, n_build, n_part, n_other, n_agri, n_nat, len(geoms))
    return LabelResult(tile, fp, skipped=False, building_px=n_build, partial_px=n_part, other_px=n_other,
                       agricultural_px=n_agri, other_class_px=n_nat, water_px=n_water)


def write_preview(cfg: Config, tile: str, factor: int = 10) -> None:
    """PNG: the composite's true colour (decimated by ``factor``) with building coverage in red, other_human_made in orange agricultural in green and other in olive."""
    comp = next(r for y, m in cfg.window.months() if (r := composite_path(tile, y, m)).exists())
    with label_path(tile).read() as lp, rasterio.open(lp) as lab:
        shape = (lab.height // factor, lab.width // factor)
        cov = lab.read(2, out_shape=shape, resampling=Resampling.average).astype(np.float32) / 100
        ocov = lab.read(3, out_shape=shape, resampling=Resampling.average).astype(np.float32) / 100
        acov = lab.read(4, out_shape=shape, resampling=Resampling.average).astype(np.float32) / 100
        ncov = lab.read(6, out_shape=shape, resampling=Resampling.average).astype(np.float32) / 100
    with comp.read() as cp, rasterio.open(cp) as ds:
        names = list(ds.descriptions)
        idx = [names.index(b) + 1 for b in ("B04", "B03", "B02")] if "B04" in names else [3, 2, 1]
        rgb = ds.read(idx, out_shape=shape, resampling=Resampling.average).astype(np.float32)
    valid = rgb.max(axis=0) > 0
    hi = np.percentile(rgb[:, valid], 98) if valid.any() else 1.0
    img = np.clip(rgb / max(float(hi), 1.0), 0, 1)
    alpha = np.clip(cov * 8, 0, 1)            # a tile with 12% building coverage shows fully red
    red = np.array([1.0, 0.1, 0.1], np.float32)[:, None, None]
    img = img * (1 - alpha) + red * alpha
    oalpha = np.clip(ocov * 4, 0, 1) * (1 - alpha)        # other_human_made in orange, under buildings
    img = img * (1 - oalpha) + np.array([1.0, 0.6, 0.1], np.float32)[:, None, None] * oalpha
    aalpha = np.clip(acov * 3, 0, 1) * (1 - alpha) * (1 - oalpha)      # agricultural in green, under the others
    img = img * (1 - aalpha) + np.array([0.2, 0.8, 0.2], np.float32)[:, None, None] * aalpha
    nalpha = np.clip(ncov * 2, 0, 1) * (1 - alpha) * (1 - oalpha) * (1 - aalpha)     # other in olive, lowest
    img = img * (1 - nalpha) + np.array([0.6, 0.6, 0.2], np.float32)[:, None, None] * nalpha
    img[:, ~valid & (cov == 0) & (ocov == 0) & (acov == 0) & (ncov == 0)] = 0
    with label_preview_path(tile).write() as staged, rasterio.open(
            staged, "w", driver="PNG", height=shape[0], width=shape[1], count=3, dtype="uint8") as dst:
        dst.write((img * 255).astype(np.uint8))
