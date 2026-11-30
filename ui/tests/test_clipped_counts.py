"""Clipped class counts: only pixels whose centre lies inside the polygon (analysis seam)."""
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, box

from landcover_ui import classmap

X0, Y0 = 700000.0, 3600000.0          # top-left corner of the synthetic raster (EPSG:32636, 10 m pixels)
_TO_LL = Transformer.from_crs(32636, 4326, always_xy=True)


def write_map(path, arr, nodata=255):
    prof = dict(driver="GTiff", dtype="uint8", count=1, height=arr.shape[0], width=arr.shape[1], crs="EPSG:32636",
                transform=Affine(10, 0, X0, 0, -10, Y0), nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr, 1)
    return path


def lonlat(geom):
    """A polygon given in raster pixel units (col, row) as a WGS84 geometry."""
    def conv(ring):
        return [_TO_LL.transform(X0 + c * 10, Y0 - r * 10) for c, r in ring.coords]
    def one(p):
        return Polygon(conv(p.exterior), [conv(h) for h in p.interiors])
    return MultiPolygon([one(p) for p in geom.geoms]) if hasattr(geom, "geoms") else one(geom)


def hist(a):
    vals, n = np.unique(a[a != 255], return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, n)}


@pytest.fixture()
def arr():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, (30, 40), dtype=np.uint8)
    a[:, :5] = 255                      # a nodata band on the left
    return a


def test_counts_only_pixels_inside_the_polygon(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    r = classmap.count_classes_in_polygon(p, lonlat(box(10, 4, 25, 14)))      # cols 10..24, rows 4..13
    sub = arr[4:14, 10:25]
    assert r["counts"] == hist(sub)
    assert r["total"] == sub.size and r["nodata"] == 0
    assert r["polygon_pixels"] == 150 and r["coverage"] == 1.0
    assert r["pixel_area_m2"] == pytest.approx(100.0)


def test_nodata_inside_only_and_coverage_over_nodata(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    r = classmap.count_classes_in_polygon(p, lonlat(box(2, 0, 12, 10)))       # straddles the nodata band
    sub = arr[0:10, 2:12]
    assert r["nodata"] == 30 and r["total"] == 70
    assert r["counts"] == hist(sub)
    assert r["polygon_pixels"] == 100 and r["coverage"] == pytest.approx(0.7)


def test_polygon_partly_off_the_raster_counts_off_extent_centres_in_polygon_pixels(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    r = classmap.count_classes_in_polygon(p, lonlat(box(35, 25, 45, 35)))     # 5 cols x 5 rows on, the rest off
    sub = arr[25:30, 35:40]
    assert r["counts"] == hist(sub) and r["total"] == 25 and r["nodata"] == 0
    assert r["polygon_pixels"] == 100 and r["coverage"] == pytest.approx(0.25)


def test_polygon_wholly_off_the_raster_has_zero_coverage(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    r = classmap.count_classes_in_polygon(p, lonlat(box(100, 100, 110, 110)))
    assert r["counts"] == {} and r["total"] == 0 and r["nodata"] == 0
    assert r["polygon_pixels"] == 100 and r["coverage"] == 0.0


def test_a_hole_is_not_counted(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    donut = Polygon(box(10, 5, 30, 25).exterior.coords, [box(15, 10, 25, 20).exterior.coords])
    r = classmap.count_classes_in_polygon(p, lonlat(donut))
    expect = hist(arr[5:25, 10:30]).copy()
    for k, v in hist(arr[10:20, 15:25]).items():
        expect[k] -= v
    assert r["counts"] == {k: v for k, v in expect.items() if v}
    assert r["polygon_pixels"] == 400 - 100


def test_multipolygon_counts_every_part(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    r = classmap.count_classes_in_polygon(p, lonlat(MultiPolygon([box(6, 0, 10, 4), box(30, 20, 38, 28)])))
    both = np.concatenate([arr[0:4, 6:10].ravel(), arr[20:28, 30:38].ravel()])
    assert r["counts"] == hist(both) and r["polygon_pixels"] == 16 + 64


def test_pixel_centre_rule_not_all_touched(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    # the edges cut pixels through the middle: only pixels whose centre (at +0.5) is inside count
    r = classmap.count_classes_in_polygon(p, lonlat(box(10.6, 5.4, 19.4, 8.6)))   # centres 11.5..18.5, 5.5..8.5
    assert r["polygon_pixels"] == 8 * 4
    assert r["counts"] == hist(arr[5:9, 11:19])


def test_sub_pixel_polygon_raises_the_dedicated_error(tmp_path, arr):
    p = write_map(tmp_path / "m.tif", arr)
    with pytest.raises(classmap.PolygonTooSmallError, match="smaller than a map pixel"):
        classmap.count_classes_in_polygon(p, lonlat(box(10.1, 10.1, 10.4, 10.4)))
    assert issubclass(classmap.PolygonTooSmallError, classmap.ClassMapError)


def test_strips_give_the_same_answer_and_only_the_bbox_window_is_read(tmp_path, arr, monkeypatch):
    p = write_map(tmp_path / "m.tif", arr)
    poly = lonlat(box(10, 4, 25, 14))
    whole = classmap.count_classes_in_polygon(p, poly)
    assert classmap.count_classes_in_polygon(p, poly, block_pixels=20) == whole
    windows = []
    real = rasterio.io.DatasetReader.read
    def spy(self, *a, **k):
        windows.append(k.get("window"))
        return real(self, *a, **k)
    monkeypatch.setattr(rasterio.io.DatasetReader, "read", spy)
    classmap.count_classes_in_polygon(p, poly, block_pixels=20)
    assert windows and all(w.col_off >= 10 and w.col_off + w.width <= 25 for w in windows)
    assert min(w.row_off for w in windows) == 4 and max(w.row_off + w.height for w in windows) == 14
