"""Builds the sampled-pixel Parquet table by streaming chips from Planetary Computer."""

import logging
import math
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rasterio.warp import transform as warp_transform

from landcover import planetary
from landcover.classes import CLASS_NAMES, NODATA, map_worldcover
from landcover.config import ChipSpec, Config
from landcover.features import FEATURE_NAMES, FEATURE_VERSION, HALO, compute_features, to_storage

log = logging.getLogger(__name__)

_SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def season_of(month: int) -> str:
    return _SEASONS[month]


def block_id(lon: float, lat: float, size_deg: float = 2.0) -> str:
    return f"{math.floor(lon / size_deg)}_{math.floor(lat / size_deg)}"


def sample_pixels(
    labels: np.ndarray, valid: np.ndarray, cap_per_class: int, rng: np.random.Generator
) -> np.ndarray:
    """Flat indices of up to `cap_per_class` random valid, labelled pixels per class."""
    usable = valid & (labels != NODATA)
    flat_labels = labels.ravel()
    picked = []
    for cls in CLASS_NAMES:
        idx = np.flatnonzero(usable.ravel() & (flat_labels == cls))
        if len(idx) > cap_per_class:
            idx = rng.choice(idx, cap_per_class, replace=False)
        picked.append(idx)
    return np.sort(np.concatenate(picked))


def build_dataset(cfg: Config) -> Counter:
    """Stream every configured chip, write the Parquet table, return pixels per class."""
    rng = np.random.default_rng(cfg.seed)
    catalog = planetary.open_catalog(cfg.stac_url)
    tables = []
    for chip in cfg.chips:
        try:
            tables.extend(_process_chip(cfg, catalog, chip, rng))
        except Exception:
            log.exception("Chip %s failed, skipping", chip.id)
    if not tables:
        raise RuntimeError("No chips produced any pixels")

    table = pa.concat_tables(tables)
    table = table.replace_schema_metadata(
        {"feature_version": FEATURE_VERSION, "feature_names": ",".join(FEATURE_NAMES)}
    )
    cfg.table_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, cfg.table_path, compression="zstd")
    return Counter(table.column("label").to_pylist())


def _process_chip(
    cfg: Config, catalog, chip: ChipSpec, rng: np.random.Generator
) -> list[pa.Table]:
    candidates = planetary.find_scenes(
        catalog, chip.lon, chip.lat, cfg.year, cfg.max_scene_cloud
    )
    tables, used_dates, used_seasons = [], set(), set()
    labels_by_grid = {}
    for item in candidates:
        if len(tables) >= cfg.dates_per_chip:
            break
        date = item.datetime.date()
        # Overlapping tiles share acquisition dates; prefer one scene per season.
        if date in used_dates or season_of(date.month) in used_seasons:
            continue
        s2 = planetary.read_s2_chip(
            item, chip.lon, chip.lat, cfg.chip_size, cfg.invalid_scl, halo=HALO
        )
        if s2 is None:
            continue
        valid = s2.crop(s2.scene.valid)
        if valid.mean() < cfg.min_valid_fraction:
            continue

        grid = (s2.crs.to_string(), tuple(s2.transform))
        if grid not in labels_by_grid:
            worldcover = planetary.read_worldcover(catalog, s2.crs, s2.transform, cfg.chip_size)
            labels_by_grid[grid] = map_worldcover(worldcover)
        labels = labels_by_grid[grid]

        # Features see the halo, as they do in blocked prediction; only the chip is sampled.
        features = to_storage(s2.crop(compute_features(s2.scene)))
        idx = sample_pixels(labels, valid, cfg.pixels_per_class_per_chip, rng)
        rows, cols = np.unravel_index(idx, labels.shape)
        xs, ys = s2.transform * (cols + 0.5, rows + 0.5)
        lons, lats = warp_transform(s2.crs, "EPSG:4326", xs, ys)

        columns = {name: features[i].ravel()[idx] for i, name in enumerate(FEATURE_NAMES)}
        columns["label"] = labels.ravel()[idx]
        n = len(idx)
        columns.update(
            chip_id=[chip.id] * n,
            scene_id=[item.id] * n,
            date=[date] * n,
            season=[season_of(date.month)] * n,
            lon=np.asarray(lons, dtype=np.float64),
            lat=np.asarray(lats, dtype=np.float64),
            subregion=[chip.subregion] * n,
            country=[chip.country] * n,
            block_id=[block_id(chip.lon, chip.lat)] * n,
            split=["train"] * n,
        )
        tables.append(pa.table(columns))
        used_dates.add(date)
        used_seasons.add(season_of(date.month))
        log.info(
            "Chip %s: %s (%s), %d pixels, valid %.0f%%",
            chip.id, item.id, date, n, 100 * valid.mean(),
        )
    if not tables:
        log.warning("Chip %s: no usable scene found", chip.id)
    return tables
