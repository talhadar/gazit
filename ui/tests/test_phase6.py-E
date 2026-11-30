"""Phase 6: transition matrix, top changes, grid check and the compare route's transitions."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
rasterio = pytest.importorskip("rasterio")
from affine import Affine  # noqa: E402

from landcover_ui import classmap  # noqa: E402

from ui.tests.test_phase8 import job, write_class  # noqa: E402,F401


def write(path, arr, origin=(700000.0, 3600000.0), res=10, nodata=255):
    h, w = arr.shape
    prof = dict(driver="GTiff", dtype="uint8", count=1, height=h, width=w, crs="EPSG:32636",
                transform=Affine(res, 0, origin[0], 0, -res, origin[1]), nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.uint8), 1)
    return path


def test_matrix_counts_appearing_and_disappearing_classes(tmp_path):
    a = np.array([[0, 0, 1, 1], [1, 1, 255, 2]])
    b = np.array([[0, 1, 1, 1], [3, 1, 4, 255]])
    r = classmap.transition_matrix(write(tmp_path / "a.tif", a), write(tmp_path / "b.tif", b))
    assert r["available"] and r["codes"] == [0, 1, 3]       # 3 appears; 2 and 4 only sit on excluded pixels
    m = dict(zip(r["codes"], r["matrix"]))
    assert m[0] == [1, 1, 0] and m[1] == [0, 3, 1] and m[3] == [0, 0, 0]
    assert r["excluded"] == 2 and r["total"] == 6


def test_blocks_give_the_same_matrix(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 4, (37, 23)), rng.integers(0, 4, (37, 23))
    pa, pb = write(tmp_path / "a.tif", a), write(tmp_path / "b.tif", b)
    assert classmap.transition_matrix(pa, pb, block_pixels=50) == classmap.transition_matrix(pa, pb)


def test_different_grids_give_a_reason_and_no_matrix(tmp_path):
    a = np.zeros((4, 4))
    for kw in ({"origin": (700010.0, 3600000.0)}, {"res": 20}):
        r = classmap.transition_matrix(write(tmp_path / "a.tif", a), write(tmp_path / "b.tif", a, **kw))
        assert r["available"] is False and "grid" in r["reason"] and "matrix" not in r
    r = classmap.transition_matrix(write(tmp_path / "a.tif", a), write(tmp_path / "c.tif", np.zeros((4, 5))))
    assert r["available"] is False


def test_top_changes_are_ordered_and_show_share_of_source():
    codes, m = [0, 1, 2], [[50, 30, 20], [5, 90, 5], [0, 40, 60]]
    top = classmap.top_changes(codes, m, limit=3)
    assert [(t["from"], t["to"], t["pixels"]) for t in top] == [(2, 1, 40), (0, 1, 30), (0, 2, 20)]
    assert top[0]["share"] == pytest.approx(40.0) and top[1]["share"] == pytest.approx(30.0)
    assert all(t["from"] != t["to"] for t in classmap.top_changes(codes, m))
    assert len(classmap.top_changes(codes, m)) == 5 and classmap.top_changes([0], [[5]]) == []


def test_compare_route_matrix_matches_the_per_class_table(job):
    p = {"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"}
    d = job.get("/api/compare", params=p).json()
    t = d["transitions"]
    assert t["available"]
    rows = {c["code"]: c for c in d["classes"]}
    for i, code in enumerate(t["codes"]):
        assert sum(t["matrix"][i]) + t["excluded"] >= 0 and sum(t["matrix"][i]) <= rows[code]["from"]["pixels"]
    assert 2 not in t["codes"] and 2 not in rows
    HUMAN = 25      # the fixture's 5x5 class-2 block: left out of the table, counted in "excluded"
    assert t["excluded"] + t["total"] == sum(r["from"]["pixels"] for r in rows.values()) + d["from"]["nodata"] + HUMAN
    assert t["top"] == classmap.top_changes(t["codes"], t["matrix"])


def test_compare_route_with_different_grids_keeps_the_class_table(job):
    write(job.folder / "field_202104_class.tif", np.ones((10, 10)), origin=(800000.0, 3600000.0))
    d = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"}).json()
    assert d["transitions"]["available"] is False and d["transitions"]["reason"]
    assert d["classes"]
