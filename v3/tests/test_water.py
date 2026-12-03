import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from landcover.composite_core import CompositeParams
from landcover.search import Scene
from landcover_v3.config import Config
from landcover_v3.paths import water_share_path
from landcover_v3.water import (backfill_plan, backfill_water, build_water_share, composite_params,
                                water_share_20m)
from conftest import local, make_cfg

P = CompositeParams(scl_bad=frozenset({0, 1, 3, 8, 9, 10}), dilate_classes=frozenset({3, 8, 9}), dilation_px=0)


def scl(*rows):
    return np.array(rows, np.uint8)


def test_share_of_valid_observations_excludes_invalid():
    # pixel columns: [water,water,water] / [water,land,land] / [cloud,water,land] / [cloud,cloud,cloud]
    stack = [scl([6, 6, 9, 9]), scl([6, 4, 6, 9]), scl([6, 4, 4, 8])]
    share = water_share_20m(stack, P)
    assert share[0, 0] == pytest.approx(1.0)
    assert share[0, 1] == pytest.approx(1 / 3)
    assert share[0, 2] == pytest.approx(1 / 2)   # one cloud (9) excluded from the denominator
    assert np.isnan(share[0, 3]) and share.dtype == np.float32


def test_all_invalid_classes_never_count_as_water_or_valid():
    # saturated(1), nodata(0), shadow(3) are invalid; vegetation(4) is valid land
    share = water_share_20m([scl([0, 1, 3, 4])], P)
    assert np.isnan(share[0, :3]).all() and share[0, 3] == 0


def test_cloud_dilation_follows_compositing_settings():
    s = scl([4, 9, 4, 4, 4, 6])
    near = CompositeParams(scl_bad=P.scl_bad, dilate_classes=P.dilate_classes, dilation_px=1)
    share = water_share_20m([s], near)
    assert np.isnan(share[0, [0, 1, 2]]).all() and share[0, 3] == 0 and share[0, 5] == 1


def test_composite_params_come_from_config():
    cfg = Config.model_validate({**make_cfg().model_dump(mode="json"),
                                 "compositing": {"scl_bad": [0], "dilate_classes": [], "dilation_px_20m": 0}})
    p = composite_params(cfg)
    assert p.scl_bad == {0} and p.dilation_px == 0
    assert composite_params(make_cfg()) == CompositeParams(dilation_px=2)  # default = shared compositing default


class FakeFetcher:
    """Serves synthetic SCL GeoTIFFs for products named in ``data``."""

    def __init__(self, tmp, data):
        self.tmp, self.data, self.calls = tmp, data, 0

    def fetch(self, product_id, band, href):
        from landcover.s3fetch import Fetched
        assert band == "SCL"
        self.calls += 1
        path = self.tmp / f"{product_id}.tif"
        arr = self.data[product_id]
        with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=1, height=arr.shape[0], width=arr.shape[1],
                           crs=CRS.from_epsg(32636), transform=from_origin(0, 200, 20, 20)) as ds:
            ds.write(arr, 1)
        return Fetched(path, 1)


def scene(pid, day, tile="36RUV", month=3):
    return Scene(tile, f"2021-{month:02d}-{day:02d}T08:00:00Z", pid, "05.00", None, None, {"SCL": f"s3://b/{pid}"})


def test_build_writes_10m_sidecar_and_is_idempotent(tmp_path):
    cfg = make_cfg()
    data = {"a": np.full((4, 4), 4, np.uint8), "b": np.full((4, 4), 4, np.uint8)}
    data["a"][0, 0] = 6
    data["b"][0, 0] = 6
    data["b"][1, 1] = 9       # cloud: excluded
    data["a"][1, 1] = 6
    scenes = [scene("a", 5), scene("b", 15), scene("other-month", 5, month=4)]
    f = FakeFetcher(tmp_path, data)
    assert build_water_share("36RUV", 2021, 3, scenes, f, cfg) == "built"
    out = local(water_share_path("36RUV", 2021, 3))
    assert out.name == "36RUV_202103_water_share.tif"
    with rasterio.open(out) as ds:
        assert ds.dtypes == ("float32",) and ds.shape == (8, 8)       # 20 m -> 10 m
        assert ds.transform.a == 10 and ds.transform.f == 200
        arr = ds.read(1)
    assert (arr[:2, :2] == 1).all()          # water in both scenes
    assert (arr[2:4, 2:4] == 1).all()        # (1,1): only the clean scene counted, and it is water
    assert arr[4:, 4:].max() == 0
    assert f.calls == 2
    assert build_water_share("36RUV", 2021, 3, scenes, f, cfg) == "skipped" and f.calls == 2   # current
    assert build_water_share("36RUV", 2021, 3, scenes, f, cfg, force=True) == "built"
    assert build_water_share("36RUV", 2021, 3, scenes[:1], f, cfg) == "built"                  # scene set changed
    cfg2 = Config.model_validate({**cfg.model_dump(mode="json"), "compositing": {"dilation_px_20m": 0}})
    assert build_water_share("36RUV", 2021, 3, scenes[:1], f, cfg2) == "built"                 # settings changed


def test_no_scenes_is_reported_not_written():
    assert build_water_share("36RUV", 2021, 3, [], None, make_cfg()) == "missing"
    assert not water_share_path("36RUV", 2021, 3).exists()


def test_backfill_plan_covers_year_and_gaza_lags():
    cfg = Config.model_validate({
        **make_cfg().model_dump(mode="json"),
        "tiles": {"train": ["36RUV", "36SXA"], "holdout": ["40RCN"]},
        "water": {"extra": [{"tile": "36RXV", "months": ["2022-01", "2022-07"]}]}})
    plan = backfill_plan(cfg)
    assert len([p for p in plan if p[0] != "36RXV"]) == 3 * 12
    gaza = {(y, m) for t, y, m in plan if t == "36RXV"}
    assert {(2022, 1), (2022, 7)} <= gaza
    assert {(2021, 10), (2021, 7), (2021, 4), (2021, 1)} <= gaza        # lags of 2022-01 (3, 6, 9, 12)
    assert {(2022, 4), (2022, 1), (2021, 10), (2021, 7)} <= gaza        # lags of 2022-07
    assert backfill_plan(cfg, ["40RCN"]) == [("40RCN", 2021, m) for m in range(1, 13)]


def test_backfill_continues_after_a_failure_and_summarises(tmp_path):
    cfg = make_cfg()
    data = {"a": np.full((2, 2), 6, np.uint8)}
    f = FakeFetcher(tmp_path, data)
    tables = {("T1", 2021): [scene("a", 3, "T1", month=1)], ("T2", 2021): [scene("zz", 3, "T2", month=2)]}
    plan = [("T1", 2021, 1), ("T2", 2021, 2), ("T1", 2021, 5), ("T1", 2021, 1)]
    s = backfill_water(plan, lambda t, y: tables[(t, y)], f, cfg)
    assert (s.built, s.skipped) == (1, 1)
    assert [x[:3] for x in s.failed] == [("T2", 2021, 2)] and s.missing == [("T1", 2021, 5)]
