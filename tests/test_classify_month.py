import json

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import Polygon, box

from landcover import classify_month as cm
from landcover import classmap_store as store
from landcover.aoi import GridTile
from landcover.classify_month import ClassifyError, PREDICT_BUFFER_PX, classify_month, crop_to_polygon
from landcover.composite_io import _write_cog
from landcover.mosaic import polygon_mask, project_geometry, target_grid
from landcover.predict import COLORMAP, _write_cog as write_class

EPSG = 32636
YEAR, MONTH = 2024, 3
AOI = Polygon([(33.50, 31.50), (33.53, 31.50), (33.50, 31.53)])  # triangle: bbox has outside pixels
POLY = project_geometry(AOI, 4326, EPSG)
B = PREDICT_BUFFER_PX
TR0, H0, W0 = target_grid(POLY)
TRB, HB, WB = target_grid(POLY, B)


def write_tile(tmp_path):
    """One tile covering the whole buffered grid (+margin); reflectance encodes the column, day 7, clean."""
    h, w = HB + 40, WB + 40
    stack = np.zeros((7, h, w), np.int16)
    stack[:5] = (np.arange(w) % 3000)[None, None, :] + 1
    stack[5] = 7
    tr = Affine(10, 0, TRB.c - 200, 0, -10, TRB.f + 200)
    p = tmp_path / "A.tif"
    _write_cog(p, stack, tr, CRS.from_epsg(EPSG))
    return p


def fake_predictor(calls):
    """Class = 1 for every valid pixel; records the image it was given."""
    def predict(image, month, out_dir):
        with rasterio.open(image) as ds:
            calls.append((image.name, month, ds.read(), ds.transform))
            q = ds.read(7)
            prof = dict(driver="GTiff", dtype="uint8", height=ds.height, width=ds.width, crs=ds.crs,
                        transform=ds.transform, nodata=255)
        cls = np.where(q < 2, 1, 255).astype(np.uint8)
        out = out_dir / (image.stem + "_class.tif")
        write_class(out, cls, prof, COLORMAP)
        return out
    return predict


@pytest.fixture
def result(tmp_path):
    comp = write_tile(tmp_path)
    calls = []
    res = classify_month(AOI, [GridTile("A", EPSG, box(33, 31, 34, 32))], YEAR, MONTH, tmp_path / "job", "aoi",
                         fake_predictor(calls), composite_for=lambda t, y, m: comp)
    return res, calls, tmp_path / "job"


def test_predictor_sees_unmasked_buffered_image(result):
    res, calls, _ = result
    name, month, data, tr = calls[0]
    assert month == MONTH and data.shape == (7, HB, WB) and tr.c == TRB.c and tr.f == TRB.f
    assert (data[6] == 0).all()  # real imagery everywhere, including outside the polygon


def test_image_and_class_map_share_grid_and_buffer_is_gone(result):
    res, _, job = result
    assert not (job / "aoi_202403.tif").exists() and res.quality.name == "aoi_202403_quality.tif"
    with rasterio.open(res.quality) as i, rasterio.open(res.class_map) as c:
        assert (i.height, i.width) == (c.height, c.width) == (H0, W0)
        assert i.transform == c.transform and i.crs == c.crs
        assert i.transform.c == TR0.c and i.transform.f == TR0.f
    assert not (job / "work").exists()
    assert res.stats["height"] == H0 and res.stats["width"] == W0 and res.stats["buffer_px"] == 0


def test_quality_raster_is_slim_and_matches_buffered_mosaic(result):
    res, calls, _ = result
    with rasterio.open(res.quality) as i:
        img = i.read()
        assert i.count == 2 and i.dtypes == ("uint8", "uint8") and i.compression.value == "DEFLATE"
    inside = polygon_mask(POLY, TR0, H0, W0)
    buffered = calls[0][2][:, B:B + H0, B:B + W0]
    np.testing.assert_array_equal(img[0][inside], buffered[5][inside])  # day, no shift
    np.testing.assert_array_equal(img[1][inside], buffered[6][inside])  # quality


def test_masking_outside_polygon(result):
    res, *_ = result
    inside = polygon_mask(POLY, TR0, H0, W0)
    with rasterio.open(res.quality) as i, rasterio.open(res.class_map) as c:
        img, cls = i.read(), c.read(1)
        assert c.nodata == 255
    assert (img[0][~inside] == 0).all() and (img[1][~inside] == 2).all()
    assert (cls[~inside] == 255).all() and (cls[inside] == 1).all()


def test_stats_written_and_inside_only(result):
    res, *_ = result
    st = json.loads(res.stats_path.read_text())
    assert st["classified"] and st["pct_clean"] == 100.0 and st["masked"] is True


def test_size_mismatch_is_an_error(tmp_path):
    comp = write_tile(tmp_path)
    with rasterio.open(comp) as ds:
        data = ds.read(window=((0, 30), (0, 30)))
        prof = dict(driver="GTiff", dtype="uint8", height=30, width=30, crs=ds.crs, transform=ds.transform)
    write_class(tmp_path / "c.tif", np.zeros((30, 30), np.uint8), prof)
    with pytest.raises(ClassifyError):
        crop_to_polygon(AOI, comp, tmp_path / "c.tif", tmp_path / "oi.tif", tmp_path / "oc.tif")


def test_refined_manifest_is_copied_with_new_name(tmp_path):
    comp = write_tile(tmp_path)
    base = fake_predictor([])

    def refined(image, month, out_dir):
        p = base(image, month, out_dir)
        r = p.with_name(p.name.replace("_class", "_refined_class"))
        p.rename(r)
        r.with_name(r.name.replace("_class.tif", ".json")).write_text(json.dumps(
            {"kind": "refined_prediction", "classes": {"4": "building"}, "class_map": r.name}))
        return r

    res = classify_month(AOI, [GridTile("A", EPSG, box(33, 31, 34, 32))], YEAR, MONTH, tmp_path / "job", "aoi",
                         refined, composite_for=lambda t, y, m: comp)
    meta = json.loads(res.class_manifest.read_text())
    assert meta["classes"] == {"4": "building"} and meta["class_map"] == res.class_map.name


# --------------------------------------------------------------------------- class map store

TILES = [GridTile("A", EPSG, box(33, 31, 34, 32))]


def _no_composites(t, y, m):
    raise AssertionError("a reused month must not be mosaicked")


@pytest.fixture
def stored(tmp_path):
    """A first, classifying call for model ``m1`` (publishes to the store)."""
    comp = write_tile(tmp_path)
    calls = []
    first = classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "job1", "aoi", fake_predictor(calls),
                           composite_for=lambda t, y, m: comp, model_run="m1")
    return first, calls, comp, tmp_path


def test_first_call_classifies_and_publishes(stored):
    first, calls, _, _ = stored
    assert len(calls) == 1 and first.reused is False
    entry = store.entry_ref(AOI, "m1", None, cm.CLASSMAP_VERSION)
    assert store.is_complete(entry, YEAR, MONTH)


def test_second_call_copies_without_predicting_or_mosaicking(stored):
    first, calls, _, tmp = stored
    again = classify_month(AOI, TILES, YEAR, MONTH, tmp / "job2", "other", fake_predictor(calls),
                           composite_for=_no_composites, model_run="m1")
    assert len(calls) == 1 and again.reused is True
    assert again.class_map == tmp / "job2" / "other_202403_class.tif"
    assert again.class_map.read_bytes() == first.class_map.read_bytes()
    assert again.quality.read_bytes() == first.quality.read_bytes()
    assert again.stats == first.stats and again.stats_path.exists()


def test_a_different_model_run_or_refine_run_misses(stored):
    _, calls, comp, tmp = stored
    for i, kw in enumerate([{"model_run": "m2"}, {"model_run": "m1", "refine_run": "s2"}]):
        res = classify_month(AOI, TILES, YEAR, MONTH, tmp / f"j{i}", "aoi", fake_predictor(calls),
                             composite_for=lambda t, y, m: comp, **kw)
        assert res.reused is False
    assert len(calls) == 3


def test_a_different_classmap_version_misses(stored, monkeypatch):
    _, calls, comp, tmp = stored
    monkeypatch.setattr(cm, "CLASSMAP_VERSION", cm.CLASSMAP_VERSION + 1)
    res = classify_month(AOI, TILES, YEAR, MONTH, tmp / "j", "aoi", fake_predictor(calls),
                         composite_for=lambda t, y, m: comp, model_run="m1")
    assert res.reused is False and len(calls) == 2


def test_no_reuse_classifies_again_and_overwrites_the_entry(stored):
    first, calls, comp, tmp = stored
    entry = store.entry_ref(AOI, "m1", None, cm.CLASSMAP_VERSION)
    stale = entry / "202403_class.tif"
    with stale.write() as p:
        p.write_bytes(b"stale")
    res = classify_month(AOI, TILES, YEAR, MONTH, tmp / "j", "aoi", fake_predictor(calls),
                         composite_for=lambda t, y, m: comp, model_run="m1", reuse=False)
    assert res.reused is False and len(calls) == 2
    with stale.read() as p:
        assert p.read_bytes() == res.class_map.read_bytes()


def test_no_publish_never_writes_the_store_but_still_reuses(tmp_path):
    comp = write_tile(tmp_path)
    calls = []
    res = classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "j1", "aoi", fake_predictor(calls),
                         composite_for=lambda t, y, m: comp, model_run="m1", publish=False)
    assert res.reused is False and not store.is_complete(
        store.entry_ref(AOI, "m1", None, cm.CLASSMAP_VERSION), YEAR, MONTH)
    classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "j2", "aoi", fake_predictor(calls),
                   composite_for=lambda t, y, m: comp, model_run="m1")      # fills the entry
    third = classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "j3", "aoi", fake_predictor(calls),
                           composite_for=_no_composites, model_run="m1", publish=False)
    assert third.reused is True and len(calls) == 2


def test_refined_manifest_is_published_and_reused(tmp_path):
    comp = write_tile(tmp_path)
    base = fake_predictor([])

    def refined(image, month, out_dir):
        p = base(image, month, out_dir)
        r = p.with_name(p.name.replace("_class", "_refined_class"))
        p.rename(r)
        r.with_name(r.name.replace("_class.tif", ".json")).write_text(json.dumps({"classes": {"4": "building"}}))
        return r

    classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "j1", "aoi", refined,
                   composite_for=lambda t, y, m: comp, model_run="m1", refine_run="s2")
    again = classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "j2", "b", refined,
                           composite_for=_no_composites, model_run="m1", refine_run="s2")
    meta = json.loads(again.class_manifest.read_text())
    assert again.reused and meta["classes"] == {"4": "building"} and meta["class_map"] == "b_202403_class.tif"


def test_a_store_entry_missing_its_rasters_is_a_miss(stored):
    _, calls, comp, tmp = stored
    entry = store.entry_ref(AOI, "m1", None, cm.CLASSMAP_VERSION)
    (entry / "202403_class.tif").delete()
    res = classify_month(AOI, TILES, YEAR, MONTH, tmp / "j", "aoi", fake_predictor(calls),
                         composite_for=lambda t, y, m: comp, model_run="m1")
    assert res.reused is False and len(calls) == 2 and store.is_complete(entry, YEAR, MONTH)


# ---- seasonal: lag mosaics on the anchor's grid ---------------------------------------------------------------

def lag_predictor(seen):
    """Seasonal-style predictor: gets the lag mosaics and writes the sidecar a seasonal run writes."""
    base = fake_predictor([])

    def predict(image, month, out_dir, lags=None):
        seen.append((image.name, [p.name for p in (lags or [])], [rasterio.open(p).shape for p in (lags or [])]))
        out = base(image, month, out_dir)
        out.with_name(out.name.replace("_class.tif", ".json")).write_text(json.dumps(
            {"model_kind": "seasonal", "lag_months": [p.stem[-6:] for p in (lags or [])]}))
        return out
    return predict


def test_lag_mosaics_are_built_on_the_anchor_grid_and_passed_to_the_predictor(tmp_path):
    comp = write_tile(tmp_path)
    seen, asked = [], []

    def composite_for(t, y, m):
        asked.append((y, m))
        return comp
    res = classify_month(AOI, [GridTile("A", EPSG, box(33, 31, 34, 32))], 2022, 1, tmp_path / "job", "aoi",
                         lag_predictor(seen), composite_for=composite_for,
                         lag_months=[(2021, 10), (2021, 7), (2021, 4)])
    assert seen == [("aoi_202201.tif", ["aoi_202110.tif", "aoi_202107.tif", "aoi_202104.tif"], [(HB, WB)] * 3)]
    assert sorted(set(asked)) == [(2021, 4), (2021, 7), (2021, 10), (2022, 1)]
    meta = json.loads(res.class_manifest.read_text())
    assert meta["model_kind"] == "seasonal" and meta["lag_months"] == ["202110", "202107", "202104"]
    assert res.stats["lag_months"] == ["202110", "202107", "202104"]
    assert not (tmp_path / "job" / "work").exists()                    # lag mosaics are intermediates too


def test_single_image_predictors_never_see_lags(tmp_path):
    comp = write_tile(tmp_path)
    res = classify_month(AOI, [GridTile("A", EPSG, box(33, 31, 34, 32))], YEAR, MONTH, tmp_path / "job", "aoi",
                         fake_predictor([]), composite_for=lambda t, y, m: comp)
    assert "lag_months" not in res.stats


def test_seasonal_and_single_image_maps_of_one_month_are_stored_and_reused_separately(tmp_path):
    comp = write_tile(tmp_path)
    tiles = [GridTile("A", EPSG, box(33, 31, 34, 32))]
    kw = dict(composite_for=lambda t, y, m: comp)
    calls = []
    single = classify_month(AOI, tiles, 2022, 1, tmp_path / "j1", "aoi", fake_predictor(calls), model_run="single_run", **kw)
    assert not single.reused and len(calls) == 1
    seen = []
    seas = classify_month(AOI, tiles, 2022, 1, tmp_path / "j2", "aoi", lag_predictor(seen), model_run="seasonal_run",
                          lag_months=[(2021, 10), (2021, 7), (2021, 4)], **kw)
    assert not seas.reused and len(seen) == 1                          # the single-image entry is not a hit
    assert json.loads(seas.class_manifest.read_text())["model_kind"] == "seasonal"
    again = classify_month(AOI, tiles, 2022, 1, tmp_path / "j3", "aoi", lag_predictor([]), model_run="seasonal_run",
                           lag_months=[(2021, 10), (2021, 7), (2021, 4)], **kw)
    assert again.reused and json.loads(again.class_manifest.read_text())["model_kind"] == "seasonal"
    back = classify_month(AOI, tiles, 2022, 1, tmp_path / "j4", "aoi", fake_predictor(calls), model_run="single_run", **kw)
    assert back.reused and back.class_manifest is None and len(calls) == 1
