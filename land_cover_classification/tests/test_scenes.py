from datetime import datetime, timezone

import numpy as np
import pystac
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform

from landcover import planetary
from landcover.scenes import SceneReport, ChipScenes, pick_seasons, season_of, select_scenes

INVALID = (0, 1, 3, 8, 9, 10)


def item(month, day=1, name=None):
    return pystac.Item(
        id=name or f"S2_2021{month:02d}{day:02d}",
        geometry=None,
        bbox=None,
        datetime=datetime(2021, month, day, tzinfo=timezone.utc),
        properties={},
    )


def clear_from(table):
    return lambda it: table.get(it.id, 0.0)


def test_season_of_month():
    assert [season_of(m) for m in (12, 1, 2, 3, 5, 6, 8, 9, 11)] == [
        "DJF", "DJF", "DJF", "MAM", "MAM", "JJA", "JJA", "SON", "SON"
    ]


def test_pick_seasons_prefers_opposite_seasons():
    clear = {"DJF": 0.9, "MAM": 1.0, "JJA": 0.85, "SON": 0.9}
    assert pick_seasons(clear, 2) == ["MAM", "SON"] or pick_seasons(clear, 2) == ["DJF", "JJA"]
    assert pick_seasons(clear, 2) == ["DJF", "JJA"] or pick_seasons(clear, 2) == ["MAM", "SON"]
    # Adjacent seasons are only chosen when nothing further apart is available.
    assert pick_seasons({"DJF": 1.0, "MAM": 1.0, "JJA": 0.9}, 2) == ["DJF", "JJA"]
    assert pick_seasons({"MAM": 1.0}, 3) == ["MAM"]
    assert pick_seasons({}, 2) == []


def test_each_chip_gets_distinct_seasons():
    items = [item(1), item(2), item(4), item(7), item(8), item(10)]
    chosen = select_scenes(items, lambda it: 1.0, dates_per_chip=3, min_clear=0.8)
    assert len(chosen.choices) == 3
    assert len(set(chosen.seasons)) == 3


def test_scenes_below_the_chip_threshold_are_rejected():
    items = [item(1, name="cloudy_winter"), item(7, name="clear_summer"), item(4, name="hazy")]
    table = {"cloudy_winter": 0.3, "clear_summer": 0.95, "hazy": 0.79}
    chosen = select_scenes(items, clear_from(table), dates_per_chip=3, min_clear=0.8)
    assert [c.item.id for c in chosen.choices] == ["clear_summer"]
    assert all(c.clear_fraction >= 0.8 for c in chosen.choices)


def test_cloudy_tile_level_leader_does_not_hide_a_clear_later_scene():
    # Tile-level order puts the cloudy-over-the-chip scene first; the next one is used.
    items = [item(6, 1, "first"), item(6, 20, "second")]
    chosen = select_scenes(items, clear_from({"first": 0.2, "second": 0.9}), 2, 0.8)
    assert [c.item.id for c in chosen.choices] == ["second"]


def test_same_date_duplicates_count_once():
    items = [item(3, 5, "orig"), item(3, 5, "reprocessed"), item(9, 5, "autumn")]
    seen = []

    def clear(it):
        seen.append(it.id)
        return 1.0

    chosen = select_scenes(items, clear, dates_per_chip=3, min_clear=0.8)
    assert "reprocessed" not in seen
    assert len(chosen.choices) == 2


def test_uncovered_chip_is_skipped_and_costs_bounded_reads():
    items = [item(1, d) for d in range(1, 20)]
    calls = []

    def clear(it):
        calls.append(it)
        return None

    chosen = select_scenes(items, clear, dates_per_chip=2, min_clear=0.8, max_checks_per_season=3)
    assert chosen.choices == []
    assert len(calls) == 3


def test_short_chips_are_reported_and_counted():
    report = SceneReport()
    two = select_scenes([item(1), item(7)], lambda it: 1.0, 3, 0.8)
    one = select_scenes([item(1)], lambda it: 1.0, 3, 0.8)
    report.add("ok", two)
    report.add("short", one)
    report.add("none", ChipScenes())
    assert report.chips == 3
    assert report.short == {"short": 1, "none": 0}
    assert report.without_scenes == 1
    assert "3 chips, 2 with fewer than 2 clear dates (1 with none)" in report.summary()


def write_scl(path, scl, origin=(600000, 3500040), res=20):
    with rasterio.open(
        path, "w", driver="GTiff", dtype="uint8", count=1, width=scl.shape[1],
        height=scl.shape[0], crs="EPSG:32636", transform=from_origin(*origin, res, res),
    ) as dst:
        dst.write(scl[None])
    return str(path)


def test_chip_clear_fraction_measures_the_chip_footprint_only(tmp_path):
    scl = np.full((400, 400), 4, dtype=np.uint8)  # 8 km tile at 20 m
    scl[:, :180] = 9  # cloud over the western part, outside the chip
    path = write_scl(tmp_path / "scl.tif", scl)
    x, y = 600000 + 250 * 20, 3500040 - 200 * 20
    lon, lat = (v[0] for v in warp_transform("EPSG:32636", "EPSG:4326", [x], [y]))

    # 64 px chip at 10 m = 32 px at 20 m, centred on column 250: well east of the cloud.
    assert planetary.chip_clear_fraction(path, lon, lat, 64, INVALID) == 1.0

    # Move the cloud under the chip (SCL columns 234-265): 16 of its 32 columns are cloudy.
    scl[:, 230:250] = 8
    path = write_scl(tmp_path / "scl2.tif", scl)
    assert planetary.chip_clear_fraction(path, lon, lat, 64, INVALID) == pytest.approx(0.5)


def test_chip_clear_fraction_is_none_when_chip_or_halo_leaves_the_tile(tmp_path):
    path = write_scl(tmp_path / "scl.tif", np.full((400, 400), 4, dtype=np.uint8))
    x, y = 600000 + 16 * 20, 3500040 - 200 * 20  # near the western edge
    lon, lat = (v[0] for v in warp_transform("EPSG:32636", "EPSG:4326", [x], [y]))
    assert planetary.chip_clear_fraction(path, lon, lat, 32, INVALID, halo=0) == 1.0
    assert planetary.chip_clear_fraction(path, lon, lat, 32, INVALID, halo=31) is None


@pytest.mark.network
def test_live_scene_finder_picks_clear_seasonal_scenes(tmp_path):
    import dataclasses

    from landcover.scenes import find_chip_scenes
    from tests.conftest import synthetic_config

    cfg = dataclasses.replace(
        synthetic_config(tmp_path), chip_size=256, dates_per_chip=3, min_valid_fraction=0.8
    )
    catalog = planetary.open_catalog("https://planetarycomputer.microsoft.com/api/stac/v1")
    chosen = find_chip_scenes(catalog, cfg, 31.20, 30.02)  # Cairo
    assert chosen.choices
    assert len(set(chosen.seasons)) == len(chosen.choices)
    assert all(c.clear_fraction >= cfg.min_valid_fraction for c in chosen.choices)
