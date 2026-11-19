import json

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import Polygon, box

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
