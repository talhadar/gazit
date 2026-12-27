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
from landcover.imagery import write_preview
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


def test_sentinel_preview_preserves_the_crop_and_quality(result):
    res, _, job = result
    with rasterio.open(job / "aoi_202403_sentinel.tif") as preview, rasterio.open(res.quality) as quality:
        assert preview.transform == quality.transform
        assert preview.bounds == quality.bounds and preview.crs == quality.crs
        np.testing.assert_array_equal(preview.read([4, 5]), quality.read())
        assert (preview.read(1)[quality.read(2) == 0] > 0).all()


def test_sentinel_preview_caps_resolution_without_changing_coverage(tmp_path):
    source, output = tmp_path / "input.tif", tmp_path / "preview.tif"
    data = np.zeros((7, 24, 5000), np.int16)
    _write_cog(source, data, TR0, CRS.from_epsg(EPSG))
    write_preview(source, output)
    with rasterio.open(source) as full, rasterio.open(output) as preview:
        assert preview.width == 2048 and preview.height > 0
        assert tuple(preview.bounds) == pytest.approx(tuple(full.bounds), abs=1e-6, rel=0)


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
    assert (tmp / "job2" / "other_202403_sentinel.tif").read_bytes() == (
        tmp / "job1" / "aoi_202403_sentinel.tif").read_bytes()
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


def test_yearly_predicts_calendar_order_with_halo_and_metadata(tmp_path, monkeypatch):
    from landcover import predict
    from landcover.config import load_config
    from landcover.features import feature_names, required_halo
    from tests.conftest import make_run
    from pathlib import Path

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v1.yaml"
    cfg = load_config(cfg_path)
    run = make_run("yearly", {"backend": "lightgbm", "model_file": "model.txt",
                              "features": feature_names(cfg.features.groups),
                              "classes": cfg.classes.names}, {"model.txt": "unused"})
    class Model:
        def predict_proba(self, x):
            return np.tile([0.0, 0.0, 1.0, 0.0], (len(x), 1))
    class Backend:
        def load(self, *args, **kwargs):
            return Model()
    monkeypatch.setattr(predict, "get_backend", lambda name: Backend())
    monkeypatch.setattr(cm, "YEARLY_BLOCK", 32)
    seen = []
    original = predict.predict_stack
    def observe(stack, model, groups, halo, nodata, n_classes):
        seen.append((stack[:, 0, halo, halo].tolist(), halo))
        return original(stack, model, groups, halo, nodata, n_classes)
    monkeypatch.setattr(predict, "predict_stack", observe)

    aoi = box(33.50, 31.50, 33.501, 31.501)
    tr, h, w = target_grid(project_geometry(aoi, 4326, EPSG), B)
    comps = {}
    months = predict.window_months(2024, 3)
    for y, m in months:
        arr = np.full((7, h, w), (y - 2020) * 1000 + m * 10, np.int16)
        arr[5] = 7
        arr[6] = 0
        path = tmp_path / f"{y}{m:02d}.tif"
        _write_cog(path, arr, tr, CRS.from_epsg(EPSG))
        comps[y, m] = path
    work = tmp_path / "job" / "work" / "aoi_202403"
    work.mkdir(parents=True)
    (work / "keep.txt").write_text("keep")
    class_tmp = tmp_path / "job" / "aoi_202403_class.tmp.tif"
    quality_tmp = tmp_path / "job" / "aoi_202403_quality.tif.tmp"
    class_tmp.write_text("class temporary")
    quality_tmp.write_text("quality temporary")
    predictor, buffer_px = cm.yearly_predictor(run, cfg_path, workers=1)  # the patches live in this process
    assert buffer_px == max(B, required_halo(cfg.features.groups))
    res = classify_month(aoi, TILES, 2024, 3, tmp_path / "job", "aoi", predictor,
                         composite_for=lambda t, y, m: comps[y, m], yearly_months=months,
                         buffer_px=buffer_px, model_run=run)
    assert seen and seen[0] == ([(y - 2020) * 1000 + m * 10 for y, m in months],
                                 required_halo(cfg.features.groups))
    with rasterio.open(res.class_map) as ds, rasterio.open(res.quality) as quality:
        inside = polygon_mask(project_geometry(aoi, 4326, EPSG), ds.transform, ds.height, ds.width)
        assert (ds.read(1)[inside] == 2).all() and (ds.read(1)[~inside] == 255).all()
        assert ds.transform == quality.transform and ds.crs == quality.crs
    assert res.stats["window_months"] == [f"{y}{m:02d}" for y, m in months]
    meta = json.loads(res.class_manifest.read_text())
    assert meta["model_kind"] == "yearly" and meta["window_months"] == res.stats["window_months"]
    assert meta["class_map"] == res.class_map.name and meta["quality"] == res.quality.name
    assert (work / "keep.txt").read_text() == "keep"
    assert class_tmp.read_text() == "class temporary" and quality_tmp.read_text() == "quality temporary"
    entry = store.entry_ref(aoi, run, None, cm.CLASSMAP_VERSION)
    assert store.is_complete(entry, 2024, 3)
    assert not store.is_complete(entry / "yearly", 2024, 3)
    reused = classify_month(aoi, TILES, 2024, 3, tmp_path / "another", "renamed", predictor,
                            composite_for=_no_composites, yearly_months=months,
                            buffer_px=buffer_px, model_run=run, publish=False)
    assert reused.reused
    copied_meta = json.loads(reused.class_manifest.read_text())
    assert copied_meta["class_map"] == reused.class_map.name and copied_meta["window_months"] == meta["window_months"]

    manifest = (run / "manifest.json").read_json()
    manifest["features"] = manifest["features"][::-1]
    (run / "manifest.json").write_json(manifest)
    with pytest.raises(ValueError, match="features do not match"):
        cm.yearly_predictor(run, cfg_path)


@pytest.mark.parametrize("difference", ["transform", "crs", "shape", "bands"])
def test_yearly_predictor_rejects_misaligned_inputs(tmp_path, difference):
    from pathlib import Path
    from landcover.config import load_config
    from landcover.features import feature_names
    from tests.conftest import make_run

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v1.yaml"
    cfg = load_config(cfg_path)
    run = make_run("aligned", {"backend": "lightgbm", "model_file": "model.txt",
                                "features": feature_names(cfg.features.groups),
                                "classes": cfg.classes.names}, {"model.txt": "unused"})
    def write(path, **changes):
        profile = dict(driver="GTiff", dtype="int16", count=7, height=8, width=8,
                       crs="EPSG:32636", transform=Affine(10, 0, 500000, 0, -10, 3500000))
        profile.update(changes)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.zeros((profile["count"], profile["height"], profile["width"]), np.int16))
    anchor, other = tmp_path / "anchor.tif", tmp_path / "other.tif"
    write(anchor)
    changed = {"transform": {"transform": Affine(10, 0, 500010, 0, -10, 3500000)},
               "crs": {"crs": "EPSG:32635"}, "shape": {"width": 9}, "bands": {"count": 6}}
    write(other, **changed[difference])
    predictor, _ = cm.yearly_predictor(run, cfg_path)
    with pytest.raises(ClassifyError, match="other.tif: expected 7 bands on the anchor grid"):
        predictor(anchor, 3, tmp_path, images=[anchor] * 11 + [other])


@pytest.mark.parametrize("line_endings", ["lf", "converted-crlf", "native-crlf"])
def test_yearly_lightgbm_model_line_endings(tmp_path, line_endings):
    from tests.conftest import make_run
    tree = b"Tree=0\nx\n"
    size = len(tree.replace(b"\n", b"\r\n")) if line_endings == "native-crlf" else len(tree)
    original = b"tree\n" + f"tree_sizes={size} 9\n".encode() + tree + b"Tree=1\ny\n"
    if line_endings != "lf":
        original = original.replace(b"\n", b"\r\n")
    run = make_run("line-endings", {}, {"model.txt": original})
    manifest = {"backend": "lightgbm", "model_file": "model.txt"}
    with cm._yearly_model_dir(run, manifest, tmp_path) as mdir:
        loaded = (mdir / "model.txt").read_bytes()
        assert loaded == (original.replace(b"\r\n", b"\n") if line_endings == "converted-crlf" else original)
    with (run / "model.txt").read() as path:
        assert path.read_bytes() == original
    assert not list(tmp_path.glob(".yearly-model-*"))


def test_yearly_predictor_loads_provided_v1_model(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    run = root / "data" / "runs" / "20261109T131912_f5160aa0"
    if not (run / "model.txt").exists():
        pytest.skip("provided v1 model is not available")
    image = tmp_path / "area_202403.tif"
    data = np.full((7, 16, 16), 1000, np.int16)
    data[5], data[6] = 7, 0
    data[6, 0, 0] = 2
    _write_cog(image, data, Affine(10, 0, 500000, 0, -10, 3500000), CRS.from_epsg(EPSG))
    predictor, _ = cm.yearly_predictor(run, root / "configs" / "v1.yaml")
    result = predictor(image, 3, tmp_path, images=[image] * 12)
    with rasterio.open(result) as ds:
        classes = ds.read(1)
        assert classes[0, 0] == 255
        assert set(np.unique(classes[1:, 1:])) <= {0, 1, 2, 3}


def test_yearly_parallel_blocks_match_a_single_process(tmp_path, monkeypatch):
    from pathlib import Path
    import lightgbm as lgb
    from landcover.config import load_config
    from landcover.features import compute_features
    from tests.conftest import make_run

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v1.yaml"
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(0)
    images = []
    for i in range(12):
        data = rng.integers(1, 3000, (7, 40, 48)).astype(np.int16)
        data[5], data[6] = 7, 0
        images.append(tmp_path / f"area_2024{i + 1:02d}.tif")
        _write_cog(images[-1], data, Affine(10, 0, 500000, 0, -10, 3500000), CRS.from_epsg(EPSG))
    stack = np.stack([rasterio.open(p).read() for p in images])
    names, feats = compute_features(stack, cfg.features.groups)
    x = feats.reshape(-1, len(names))
    y = np.digitize(x[:, 0], np.quantile(x[:, 0], [0.25, 0.5, 0.75]))
    model = lgb.train({"objective": "multiclass", "num_class": 4, "verbose": -1}, lgb.Dataset(x, y), 5)
    run = make_run("parallel", {"backend": "lightgbm", "model_file": "model.txt", "features": names,
                                "classes": cfg.classes.names}, {"model.txt": model.model_to_string()})
    monkeypatch.setattr(cm, "YEARLY_BLOCK", 16)
    maps = []
    for workers in (1, 2):
        out = tmp_path / str(workers)
        out.mkdir()
        predictor, _ = cm.yearly_predictor(run, cfg_path, workers=workers)
        with rasterio.open(predictor(images[0], 1, out, images=images)) as ds:
            maps.append(ds.read(1))
        assert not list(out.glob(".yearly-blocks-*"))
    assert len(np.unique(maps[0])) > 1
    np.testing.assert_array_equal(*maps)


def test_yearly_mosaic_cache_builds_only_the_new_month(tmp_path, monkeypatch):
    from landcover.predict import window_months

    def value(y, m):
        return (y - 2020) * 100 + m

    comps = {}
    for y, m in set(window_months(2024, 3)) | set(window_months(2024, 4)):
        stack = np.full((7, HB, WB), value(y, m), np.int16)
        stack[5], stack[6] = 7, 0
        comps[y, m] = tmp_path / f"{y}{m:02d}.tif"
        _write_cog(comps[y, m], stack, TRB, CRS.from_epsg(EPSG))
    seen, built = [], []
    original = cm.mosaic_month
    monkeypatch.setattr(cm, "mosaic_month",
                        lambda aoi, tiles, y, m, *a, **kw: built.append((y, m)) or original(aoi, tiles, y, m, *a, **kw))

    def predictor(image, month, work, *, images):
        values = []
        for path in images:
            with rasterio.open(path) as src:
                values.append(int(src.read(1).max()))
        seen.append(values)
        with rasterio.open(image) as src:
            out = work / f"{image.stem}_class.tif"
            write_class(out, np.zeros((src.height, src.width), np.uint8),
                        dict(driver="GTiff", dtype="uint8", height=src.height, width=src.width, crs=src.crs,
                             transform=src.transform, nodata=255), COLORMAP)
        return out

    cache = tmp_path / "cache"
    for month in (3, 4):
        classify_month(AOI, TILES, 2024, month, tmp_path / "job", "aoi", predictor,
                       composite_for=lambda t, y, m: comps[y, m], yearly_months=window_months(2024, month),
                       mosaic_cache=cache)
    assert len(built) == 13 and built[-1] == (2024, 4)
    assert seen == [[value(y, m) for y, m in window_months(2024, month)] for month in (3, 4)]
    assert sorted(p.name for p in cache.iterdir() if p.suffix == ".tif") == sorted(
        f"aoi_{y}{m:02d}.tif" for y, m in window_months(2024, 4))


def test_yearly_missing_tile_month_is_explicit_and_preserves_work(tmp_path):
    from landcover.predict import window_months
    comp = write_tile(tmp_path)
    existing = tmp_path / "job" / "work" / "aoi_202403" / "keep.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep")
    with pytest.raises(ClassifyError, match="A 2023-12"):
        classify_month(AOI, TILES, YEAR, MONTH, tmp_path / "job", "aoi", fake_predictor([]),
                       composite_for=lambda t, y, m: tmp_path / "missing.tif" if (y, m) == (2023, 12) else comp,
                       yearly_months=window_months(YEAR, MONTH))
    assert existing.read_text() == "keep"


def test_yearly_urban_greenery_writes_a_cleaned_map_in_its_own_store_variant(tmp_path):
    from landcover import urban_greenery as ug
    from landcover.predict import window_months
    aoi = box(33.50, 31.50, 33.506, 31.505)
    months = window_months(YEAR, MONTH)
    tr, h, w = target_grid(project_geometry(aoi, 4326, EPSG), ug.CONTEXT_PX)
    data = np.full((7, h, w), 1000, np.int16)      # NDVI 0 in every month: never cultivated
    data[5], data[6] = 7, 0
    comp = tmp_path / "comp.tif"
    _write_cog(comp, data, tr, CRS.from_epsg(EPSG))
    seen = []

    def predictor(image, month, out_dir, *, images):
        """Built-up everywhere around a 10 x 10 px park in the middle of the polygon."""
        with rasterio.open(image) as ds:
            seen.append((ds.height, ds.width, len(images)))
            prof = dict(driver="GTiff", dtype="uint8", height=ds.height, width=ds.width, crs=ds.crs,
                        transform=ds.transform, nodata=255)
        cls = np.full((prof["height"], prof["width"]), 2, np.uint8)
        cy, cx = prof["height"] // 2, prof["width"] // 2
        cls[cy - 5:cy + 5, cx - 5:cx + 5] = 1
        out = out_dir / (image.stem + "_class.tif")
        write_class(out, cls, prof, COLORMAP)
        out.with_name(image.stem + ".json").write_text(json.dumps(
            {"model_kind": "yearly", "classes": {"0": "water", "1": "agricultural", "2": "human_made", "3": "other"}}))
        return out

    with pytest.raises(ClassifyError, match="yearly model"):
        classify_month(aoi, TILES, YEAR, MONTH, tmp_path / "x", "aoi", predictor,
                       composite_for=lambda t, y, m: comp, urban_greenery=True)
    res = classify_month(aoi, TILES, YEAR, MONTH, tmp_path / "job", "aoi", predictor,
                         composite_for=lambda t, y, m: comp, yearly_months=months, model_run="m1",
                         urban_greenery=True)
    assert seen == [(h, w, 12)]       # the rule sees 1 km around the polygon
    with rasterio.open(res.class_map) as plain, rasterio.open(res.urban_class_map) as cleaned:
        assert plain.transform == cleaned.transform and plain.shape == cleaned.shape
        a, b = plain.read(1), cleaned.read(1)
    changed = a != b
    assert changed.sum() == 100 and (a[changed] == 1).all() and (b[changed] == 3).all()
    assert res.stats["urban_greenery"]["relabelled_px"] == 100
    meta = json.loads(res.urban_class_map.with_suffix(".json").read_text())
    assert meta["class_map"] == res.urban_class_map.name and meta["urban_greenery"]["version"] == ug.RULE_VERSION
    assert store.is_complete(store.entry_ref(aoi, "m1", None, cm.CLASSMAP_VERSION, ug.VARIANT), YEAR, MONTH)
    assert not store.is_complete(store.entry_ref(aoi, "m1", None, cm.CLASSMAP_VERSION), YEAR, MONTH)

    again = classify_month(aoi, TILES, YEAR, MONTH, tmp_path / "other", "renamed", predictor,
                           composite_for=_no_composites, yearly_months=months, model_run="m1",
                           urban_greenery=True)
    assert again.reused and again.urban_class_map.name == "renamed_202403_urban_class.tif"
    assert json.loads(again.urban_class_map.with_suffix(".json").read_text())["class_map"] == again.urban_class_map.name
