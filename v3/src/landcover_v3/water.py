"""The monthly water overlay: OSM water/sea (static, band 5 of the label raster) combined with the SCL water share.

Nothing is stored per month except the SCL sidecars written during compositing; ``monthly_labels`` applies the table
at read time. Per pixel, in order (``share`` is the SCL water share, ``n`` the valid SCL observations of the month):

* ``n < min_valid_obs`` (or no valid observation)         -> unlabelled
* OSM water and ``share >= water_min_share``              -> water
* OSM water and ``share`` below that                      -> unlabelled (dry, or in between)
* no OSM water and ``share >= scl_only_min_share``        -> unlabelled (SCL sees water OSM does not)
* otherwise                                               -> the static class
"""
from __future__ import annotations

import numpy as np
import rasterio

from .config import Config, WaterRule
from .labels import UNLABELLED, WATER
from .paths import composite_water_path, label_path


def apply_water_overlay(static: np.ndarray, osm_water_pct: np.ndarray, share: np.ndarray, valid_obs: np.ndarray,
                        rule: WaterRule) -> np.ndarray:
    """Static label codes -> the month's label codes (see the module docstring)."""
    osm_water = osm_water_pct >= rule.min_coverage * 100 - 1e-6
    with np.errstate(invalid="ignore"):
        enough = (valid_obs >= rule.min_valid_obs) & ~np.isnan(share)
        wet = osm_water & (share >= rule.water_min_share)
        unlabelled = ~enough | (osm_water & ~wet) | (~osm_water & (share >= rule.scl_only_min_share))
    out = static.copy()
    out[unlabelled] = UNLABELLED
    out[wet & enough] = WATER
    return out


def monthly_labels(cfg: Config, tile: str, year: int, month: int) -> np.ndarray:
    """The tile's label raster (band 1 codes) for one month: static labels with the water overlay applied."""
    with label_path(tile).read() as lp, rasterio.open(lp) as lab:
        if lab.count < 5:
            raise ValueError(f"{tile}: label raster has no water band; rebuild it with `labels build`")
        static, osm_water = lab.read(1), lab.read(5)
    with composite_water_path(tile, year, month).read() as wp, rasterio.open(wp) as ws:
        share, valid = ws.read(1), ws.read(2)
    if share.shape != static.shape:
        raise ValueError(f"{tile} {year}-{month:02d}: water sidecar {share.shape} does not match labels {static.shape}")
    return apply_water_overlay(static, osm_water, share, valid, cfg.labels.water)
