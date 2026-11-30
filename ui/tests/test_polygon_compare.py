"""Compare inside the polygon: masked transition matrix, ``poly`` on ``/api/compare``, coverage-mismatch warning."""
import numpy as np
import pytest
import rasterio
from shapely.geometry import Polygon, box

from landcover_ui import classmap, compare
from ui.tests.test_clipped_counts import lonlat, write_map
from ui.tests.test_phase8 import job  # noqa: F401  (fixture reuse)
from ui.tests.test_polygon_stats_endpoints import register


# ------------------------------------------------------------------ the masked transition matrix
@pytest.fixture()
def pair(tmp_path):
    a = np.array([[0, 0, 1, 1, 1, 1],
                  [0, 1, 255, 2, 2, 1],
                  [1, 1, 1, 1, 0, 0],
                  [1, 255, 0, 0, 0, 0]], np.uint8)
    b = np.array([[0, 1, 1, 1, 0, 0],
                  [3, 1, 4, 255, 2, 1],
                  [1, 1, 255, 0, 0, 1],
                  [0, 255, 0, 1, 1, 0]], np.uint8)
    return write_map(tmp_path / "a.tif", a), write_map(tmp_path / "b.tif", b)


def test_masked_matrix_counts_only_pixels_inside_and_leaves_the_rest_out_of_excluded(pair):
    # cols 1..4, rows 1..2 -> a: [1,255,2,2 / 1,1,1,0]  b: [1,4,255,2 / 1,255,0,0]
    r = classmap.transition_matrix(*pair, mask=lonlat(box(1, 1, 5, 3)))
    assert r["available"]
    # hand count: (1->1) (255,4 x) (2->255 x) (2->2) | (1->1) (1->255 x) (1->0) (0->0)
    assert r["codes"] == [0, 1, 2]
    m = dict(zip(r["codes"], r["matrix"]))
    assert m[0] == [1, 0, 0] and m[1] == [1, 2, 0] and m[2] == [0, 0, 1]
    assert r["total"] == 5 and r["excluded"] == 3       # the 16 pixels outside the 8-pixel box are in neither


def test_masked_matrix_with_a_polygon_off_the_raster_is_empty(pair):
    r = classmap.transition_matrix(*pair, mask=lonlat(box(100, 100, 110, 110)))
    assert r["available"] and r["matrix"] == [] and r["total"] == 0 and r["excluded"] == 0


def test_masked_matrix_is_the_same_in_strips_and_reads_only_the_bbox_window(pair, monkeypatch):
    poly = lonlat(Polygon([(0.5, 0.5), (5.5, 0.5), (3, 3.5)]))
    whole = classmap.transition_matrix(*pair, mask=poly)
    assert classmap.transition_matrix(*pair, mask=poly, block_pixels=7) == whole
    windows = []
    real = rasterio.io.DatasetReader.read
    monkeypatch.setattr(rasterio.io.DatasetReader, "read",
                        lambda self, *a, **k: (windows.append(k.get("window")), real(self, *a, **k))[1])
    classmap.transition_matrix(*pair, mask=lonlat(box(2, 1, 4, 3)), block_pixels=4)
    assert windows and all(w.col_off >= 2 and w.col_off + w.width <= 4 for w in windows)
    assert min(w.row_off for w in windows) == 1 and max(w.row_off + w.height for w in windows) == 3


def test_unmasked_matrix_is_unchanged(pair):
    r = classmap.transition_matrix(*pair)
    assert r["total"] + r["excluded"] == 24


# ------------------------------------------------------------------ the coverage warning
def side(cov):
    return {"coverage": cov}


def test_coverage_warning_only_above_the_threshold():
    assert compare.coverage_warnings(side(0.95), side(0.80), "May 2021", "Jun 2021")
    assert not compare.coverage_warnings(side(0.95), side(0.93), "May 2021", "Jun 2021")
    assert not compare.coverage_warnings(side(0.5), side(0.5), "a", "b")
    edge = compare.COVERAGE_GAP
    assert not compare.coverage_warnings(side(0.9), side(0.9 - edge), "a", "b")
    assert compare.coverage_warnings(side(0.9), side(0.9 - edge - 0.001), "a", "b")
    w = compare.coverage_warnings(side(0.95), side(0.80), "May 2021", "Jun 2021")[0]
    assert "95" in w and "80" in w and "May 2021" in w and "Jun 2021" in w


# ------------------------------------------------------------------ the endpoint
def ids(client):
    return {"a": f"job:{client.job_id}/202103", "b": f"job:{client.job_id}/202104"}


def vary_second_month(client):
    """Month 4: the class-0 corner turns into class 1, and a nodata block covers rows 5-9 / cols 15-24."""
    path = client.folder / "field_202104_class.tif"
    with rasterio.open(path, "r+") as ds:
        arr = ds.read(1)
        arr[5:15, 5:15] = 1
        arr[5:10, 15:25] = 255
        ds.write(arr, 1)


def test_without_poly_the_compare_response_is_what_it_was(job):
    d = job.get("/api/compare", params=ids(job)).json()
    assert set(d) == {"transitions", "from", "to", "classes", "warnings"}
    assert "coverage" not in d["from"] and "polygon" not in d


def test_with_poly_tables_are_clipped_and_each_side_reports_coverage(job):
    vary_second_month(job)
    p = register((0, 0, 20, 15))        # cols 0-19, rows 0-14: 300 pixels
    d = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert d["polygon"]["id"] == p["id"]
    assert d["from"]["counts"] == {"0": 100, "1": 50} and d["from"]["polygon_pixels"] == 300
    assert d["from"]["coverage"] == pytest.approx(0.5)
    # month 4 inside: the class-0 corner (100) turned into class 1, and 25 of the 50 class-1 pixels became nodata
    assert d["to"]["counts"] == {"1": 125} and d["to"]["coverage"] == pytest.approx(125 / 300)
    t = d["transitions"]
    assert t["available"] and t["codes"] == [0, 1] and t["matrix"] == [[0, 100], [0, 25]]
    assert t["total"] == 125 and t["excluded"] == 175       # nodata in either map; 300 = the polygon, nothing outside it
    assert t["top"] == [{"from": 0, "to": 1, "pixels": 100, "share": 100.0}]


def test_a_coverage_gap_adds_a_warning_and_a_small_one_does_not(job):
    p = register((0, 0, 20, 15))
    same = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert not any("cover" in w for w in same["warnings"])
    vary_second_month(job)          # 25 more nodata pixels inside: coverage 50% -> ~41.7%
    d = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert any("cover" in w.lower() for w in d["warnings"])


def test_unknown_polygon_is_404_on_compare(job):
    r = job.get("/api/compare", params=ids(job) | {"poly": "0123456789abcdef"})
    assert r.status_code == 404 and r.headers["x-polygon-problem"] == "unknown"


def test_a_sub_pixel_polygon_is_422_on_compare(job):
    p = register((10.1, 10.1, 10.4, 10.4))
    r = job.get("/api/compare", params=ids(job) | {"poly": p["id"]})
    assert r.status_code == 422 and r.headers["x-polygon-problem"] == "too-small"


def test_different_grids_fall_back_to_clipped_per_class_totals(job):
    write_map(job.folder / "field_202104_class.tif", np.ones((10, 10), np.uint8))
    p = register((0, 0, 20, 15))
    d = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert d["transitions"]["available"] is False and d["transitions"]["reason"]
    assert d["from"]["counts"] == {"0": 100, "1": 50}
    assert d["to"]["counts"] == {"1": 100} and d["to"]["polygon_pixels"] == 300   # the 10 x 10 map under the polygon
    assert d["classes"] and d["polygon"]["id"] == p["id"]


def test_model_and_class_list_warnings_still_appear_in_polygon_mode(job, monkeypatch):
    monkeypatch.setattr(compare, "warnings", lambda *a: ["different models (x and y)"])
    vary_second_month(job)
    p = register((0, 0, 20, 15))
    d = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert d["warnings"][0] == "different models (x and y)" and len(d["warnings"]) == 2    # plus the coverage gap
