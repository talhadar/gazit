import numpy as np
import rasterio
from rasterio.transform import from_origin

from landcover_v3.composite_check import check_composites, report
from landcover_v3.composite_io import BAND_NAMES, WATER_BAND_NAMES
from landcover_v3.paths import composite_path, composite_stats_path, composite_water_path
from tests.conftest import local
from tests.test_composite_io import CFG
from landcover_v3.config import Config


def small_cfg() -> Config:
    d = CFG.model_dump()
    d["tiles"] = {"train": ["36RUV"], "holdout": ["40RCN"], "gaza": []}
    d["window"] = {"start": "2026-01", "end": "2026-02"}
    return Config.model_validate(d)


def write_tif(tile, y, m, count=len(BAND_NAMES), names=BAND_NAMES, dtype="int16", stats=True, water=True):
    path = local(composite_path(tile, y, m))
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=count, dtype=dtype,
                       crs="EPSG:32636", transform=from_origin(0, 20, 10, 10)) as ds:
        ds.write(np.zeros((count, 2, 2), dtype))
        for i, n in enumerate(names[:count], 1):
            ds.set_band_description(i, n)
    if stats:
        composite_stats_path(tile, y, m).write_json({})
    if water:
        write_water(tile, y, m)


def write_water(tile, y, m, names=WATER_BAND_NAMES, dtype="float32", transform=from_origin(0, 20, 10, 10)):
    path = local(composite_water_path(tile, y, m))
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=2, dtype=dtype,
                       crs="EPSG:32636", transform=transform) as ds:
        ds.write(np.zeros((2, 2, 2), dtype))
        for i, n in enumerate(names, 1):
            ds.set_band_description(i, n)


def test_everything_missing():
    res = check_composites(small_cfg())
    assert len(res.required) == 4 and len(res.missing) == 4 and not res.ok
    assert "0/4 composites present and valid" in report(res)
    assert "missing 36RUV 2026-01" in report(res)


def test_valid_missing_and_invalid_are_told_apart():
    write_tif("36RUV", 2026, 1)
    write_tif("36RUV", 2026, 2, count=5, names=BAND_NAMES[:5])          # wrong band count
    write_tif("40RCN", 2026, 1, stats=False)                              # no stats sidecar
    res = check_composites(small_cfg())
    assert res.missing == [("40RCN", 2026, 2)]
    assert [(t, y, m) for t, y, m, _ in res.invalid] == [("36RUV", 2026, 2), ("40RCN", 2026, 1)]
    text = report(res)
    assert "1/4 composites present and valid" in text and "stats sidecar missing" in text
    assert "expected 7 int16 bands, found 5" in text and not res.ok


def test_wrong_dtype_and_names_and_unreadable():
    write_tif("36RUV", 2026, 1, dtype="uint16")
    write_tif("36RUV", 2026, 2, names=["a"] * 7)
    write_tif("40RCN", 2026, 1)
    local(composite_path("40RCN", 2026, 1)).write_bytes(b"not a tiff")
    res = check_composites(small_cfg())
    reasons = {(t, y, m): why for t, y, m, why in res.invalid}
    assert "int16" in reasons[("36RUV", 2026, 1)]
    assert "band names" in reasons[("36RUV", 2026, 2)]
    assert "unreadable" in reasons[("40RCN", 2026, 1)]


def test_ok_when_all_valid_and_selection_restricts():
    for t in ("36RUV", "40RCN"):
        for m in (1, 2):
            write_tif(t, 2026, m)
    assert check_composites(small_cfg()).ok
    assert len(check_composites(small_cfg(), ["36RUV"], [(2026, 1)]).required) == 1


def test_missing_or_bad_water_sidecar_is_reported():
    write_tif("36RUV", 2026, 1, water=False)
    write_tif("36RUV", 2026, 2, water=False); write_water("36RUV", 2026, 2, dtype="int16")
    write_tif("40RCN", 2026, 1, water=False); write_water("40RCN", 2026, 1, names=["a", "b"])
    write_tif("40RCN", 2026, 2, water=False); write_water("40RCN", 2026, 2, transform=from_origin(5, 20, 10, 10))
    res = check_composites(small_cfg())
    why = {(t, m): w for t, y, m, w in res.invalid}
    assert "water sidecar missing" in why[("36RUV", 1)] and "backfill" in why[("36RUV", 1)]
    assert "float32" in why[("36RUV", 2)]
    assert "band names" in why[("40RCN", 1)]
    assert "grid differs" in why[("40RCN", 2)]
