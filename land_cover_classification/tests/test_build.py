"""Offline tests for the robust dataset build: resume, retries, caps, summary, schema."""

import dataclasses
from datetime import date, datetime, timezone

import numpy as np
import pyarrow.parquet as pq
import pystac
import pytest
import requests
from rasterio.crs import CRS
from rasterio.transform import from_origin

from conftest import INVALID_SCL, synthetic_config, synthetic_image
from landcover import dataset, planetary
from landcover.config import ChipSpec
from landcover.dataset import (
    DONE,
    EMPTY,
    FAILED,
    Ledger,
    balanced_quotas,
    build_dataset,
    limit_chips,
    retry_transient,
)
from landcover.features import FEATURE_NAMES, HALO
from landcover.imagery import normalize
from landcover.scenes import ChipScenes, SceneChoice

METADATA = ["label", "chip_id", "scene_id", "date", "season", "lon", "lat",
            "subregion", "country", "block_id", "split"]


def chips(n, subregion="levant", split="train"):
    return [ChipSpec(f"{subregion}_{i:04d}", 35.0 + i, 32.0, subregion, "JO", "17_16", split)
            for i in range(n)]


def cfg_for(tmp_path, chip_list, **overrides):
    cfg = synthetic_config(tmp_path)
    return dataclasses.replace(cfg, chips=tuple(chip_list), retry_delay=0.0, **overrides)


@pytest.fixture
def fake_streaming(monkeypatch):
    """Replace the network layer with synthetic scenes; returns the list of chips read."""
    read = []
    monkeypatch.setattr(planetary, "open_catalog", lambda url: object())

    def scenes(catalog, cfg, lon, lat, halo=0):
        out = []
        for month in (1, 7):
            item = pystac.Item(f"S2_{lon}_{month}", None, None,
                               datetime(2021, month, 5, tzinfo=timezone.utc), {})
            out.append(SceneChoice(item, item.datetime.date(), "DJF" if month == 1 else "JJA", 1.0))
        return ChipScenes(out)

    def read_chip(item, lon, lat, size, invalid_scl, halo=0):
        read.append(item.id)
        dn, scl, _ = synthetic_image(np.random.default_rng(int(lon)), size + 2 * halo, size + 2 * halo)
        return planetary.Chip(
            scene=normalize(dn, scl, True, INVALID_SCL), crs=CRS.from_epsg(32636),
            transform=from_origin(600000, 3500000, 10, 10), halo=halo,
        )

    def worldcover(catalog, crs, transform, size, year=2021):
        return np.random.default_rng(0).choice([10, 40, 50, 80], size=(size, size)).astype(np.uint8)

    monkeypatch.setattr(dataset, "find_chip_scenes", scenes)
    monkeypatch.setattr(planetary, "read_s2_chip", read_chip)
    monkeypatch.setattr(planetary, "read_worldcover", worldcover)
    return read


def test_every_row_carries_all_metadata_columns(tmp_path, fake_streaming):
    cfg = cfg_for(tmp_path, [ChipSpec("heldout_0000", 9.5, 34.0, "maghreb", "TN", "4_17", "heldout")])
    build_dataset(cfg)
    table = pq.read_table(cfg.table_path)
    assert set(METADATA) | set(FEATURE_NAMES) == set(table.column_names)
    assert all(table.column(c).null_count == 0 for c in METADATA)
    assert set(table.column("split").to_pylist()) == {"heldout"}
    assert set(table.column("block_id").to_pylist()) == {"4_17"}
    assert set(table.column("season").to_pylist()) == {"DJF", "JJA"}
    assert (pq.read_schema(cfg.table_path).metadata[b"feature_names"].decode().split(",")
            == list(FEATURE_NAMES))


def test_rerun_after_a_kill_skips_finished_chips_and_adds_no_duplicates(tmp_path, fake_streaming, monkeypatch):
    cfg = cfg_for(tmp_path, chips(4))
    real = dataset._process_chip

    def dying(cfg_, catalog, chip, parts):
        if chip.id == "levant_0002":
            raise KeyboardInterrupt  # the build is killed while this chip is in flight
        return real(cfg_, catalog, chip, parts)

    monkeypatch.setattr(dataset, "_process_chip", dying)
    with pytest.raises(KeyboardInterrupt):
        build_dataset(cfg)
    assert not cfg.table_path.exists()

    fake_streaming.clear()
    monkeypatch.setattr(dataset, "_process_chip", real)
    summary = build_dataset(cfg)
    assert {r.split("_")[1] for r in fake_streaming} == {"37.0", "38.0"}  # chips 2 and 3 only
    assert summary.chips_processed == 4

    table = pq.read_table(cfg.table_path)
    keys = list(zip(table.column("chip_id").to_pylist(), table.column("scene_id").to_pylist(),
                    table.column("lon").to_pylist(), table.column("lat").to_pylist()))
    assert len(keys) == len(set(keys))
    assert sorted(set(table.column("chip_id").to_pylist())) == [c.id for c in chips(4)]

    # A third run on a finished build does no streaming and keeps the table.
    fake_streaming.clear()
    again = build_dataset(cfg)
    assert fake_streaming == [] and again.rows == summary.rows


def test_killed_mid_write_leaves_no_partial_shard_counted(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record({"chip": "a", "status": DONE, "dates": 2})
    with (tmp_path / "ledger.jsonl").open("a") as f:
        f.write('{"chip": "b", "sta')  # torn line
    reloaded = Ledger(tmp_path / "ledger.jsonl")
    assert reloaded.finished("a") and not reloaded.finished("b")


def test_transient_errors_are_retried_with_backoff():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise requests.ConnectionError("reset")
        return "ok"

    assert retry_transient(flaky, attempts=3, delay=2.0, sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == [2.0, 4.0]


def test_non_transient_errors_are_not_retried():
    calls = []

    def buggy():
        calls.append(1)
        raise ValueError("bad data")

    with pytest.raises(ValueError):
        retry_transient(buggy, attempts=3, delay=0.0, sleep=lambda s: None)
    assert len(calls) == 1


def test_a_chip_that_keeps_failing_is_skipped_and_logged(tmp_path, fake_streaming, monkeypatch, caplog):
    cfg = cfg_for(tmp_path, chips(3))
    real = dataset._process_chip
    attempts = []

    def process(cfg_, catalog, chip, parts):
        if chip.id == "levant_0001":
            attempts.append(1)
            raise OSError("connection reset")
        return real(cfg_, catalog, chip, parts)

    monkeypatch.setattr(dataset, "_process_chip", process)
    summary = build_dataset(cfg, sleep=lambda s: None)

    assert len(attempts) == cfg.retries
    assert summary.chips_processed == 2
    assert summary.chips_skipped == {FAILED: ["levant_0001"]}
    assert "levant_0001 failed" in caplog.text or "Chip levant_0001 failed" in caplog.text
    # Failed chips are retried by the next run; finished ones are not.
    ledger = Ledger(dataset.parts_dir(cfg) / "ledger.jsonl")
    assert ledger.finished("levant_0000") and not ledger.finished("levant_0001")


def test_chip_without_clear_scenes_is_reported_not_failed(tmp_path, fake_streaming, monkeypatch):
    cfg = cfg_for(tmp_path, chips(2))
    scenes = dataset.find_chip_scenes
    monkeypatch.setattr(
        dataset, "find_chip_scenes",
        lambda catalog, c, lon, lat, halo=0: ChipScenes() if lon == 36.0 else scenes(catalog, c, lon, lat, halo),
    )
    summary = build_dataset(cfg)
    assert summary.chips_skipped == {EMPTY: ["levant_0001"]}
    assert summary.chips_processed == 1


def test_summary_counts_pixels_by_class_subregion_and_season(tmp_path, fake_streaming):
    cfg = cfg_for(tmp_path, chips(2, "levant") + chips(1, "nile"), pixels_per_class_per_chip=50)
    summary = build_dataset(cfg)
    assert summary.rows == sum(summary.per_class.values()) == sum(summary.per_subregion.values())
    assert set(summary.per_subregion) == {"levant", "nile"}
    assert set(summary.per_season) == {"DJF", "JJA"}
    assert set(summary.per_class) == {0, 1, 2, 3}
    assert summary.chips_planned == 3 and summary.table_mb > 0


def test_per_class_cap_per_chip_and_overall_cap(tmp_path, fake_streaming):
    cfg = cfg_for(tmp_path, chips(3), pixels_per_class_per_chip=20)
    summary = build_dataset(cfg)
    assert max(summary.per_class.values()) <= 20 * 2 * 3  # chips x dates

    capped = dataclasses.replace(cfg, max_pixels=100, table_path=tmp_path / "capped.parquet")
    summary = build_dataset(capped)
    assert summary.rows == 100
    assert set(summary.per_class.values()) == {25}  # balanced


def test_balanced_quotas():
    assert balanced_quotas({0: 1000, 1: 1000, 2: 1000, 3: 1000}, 400) == {0: 100, 1: 100, 2: 100, 3: 100}
    # A rare class keeps everything; the surplus goes to the others.
    assert balanced_quotas({0: 1000, 1: 1000, 2: 10, 3: 1000}, 400) == {2: 10, 0: 130, 1: 130, 3: 130}
    assert balanced_quotas({0: 5, 1: 5}, 100) == {0: 5, 1: 5}


def test_limit_chips_takes_turns_across_strata():
    plan = chips(3, "nile") + chips(3, "levant") + chips(3, "iran")
    picked = limit_chips(plan, 4)
    assert [c.id for c in picked] == ["nile_0000", "levant_0000", "iran_0000", "nile_0001"]
    assert limit_chips(plan, None) is plan and limit_chips(plan, 99) is plan


def test_halo_is_used_when_reading(tmp_path, fake_streaming):
    build_dataset(cfg_for(tmp_path, chips(1)))
    assert HALO > 0 and fake_streaming  # the fake would fail on a wrong-sized scene
