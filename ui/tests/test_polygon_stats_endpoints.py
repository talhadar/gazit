"""``poly=<id>`` on the two stats endpoints, and the cache of clipped counts."""
import json

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box, mapping

from landcover_ui import app as app_mod
from landcover_ui import classmap, rasters
from ui.tests.test_clipped_counts import lonlat
from ui.tests.test_phase8 import job  # noqa: F401  (fixture reuse)

# The job fixture's class map (40 x 30, 10 m): class 1 on rows 5-24 / cols 5-34, class 0 on rows 5-14 / cols 5-14,
# class 2 (always excluded) on rows 20-24 / cols 30-34, nodata everywhere else.


def register(pixel_box, name="plot.geojson"):
    gj = mapping(lonlat(box(*pixel_box)))
    r = TestClient(app_mod.create_app()).post("/api/stats-polygon", json={"geojson": gj, "filename": name})
    assert r.status_code == 200, r.text
    return r.json()


def stats(job, ym="202103", **q):
    return job.get(f"/api/jobs/{job.job_id}/stats/{ym}", params=q)


def test_polygon_stats_for_a_job_month(job):
    p = register((0, 0, 20, 15))
    r = stats(job, poly=p["id"])
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["counts"] == {"0": 100, "1": 50} and d["total"] == 150
    assert d["nodata"] == 150 and d["polygon_pixels"] == 300 and d["coverage"] == pytest.approx(0.5)
    assert d["pixel_area_m2"] == pytest.approx(100.0)
    assert d["polygon"] == {"id": p["id"], "name": "plot.geojson", "area_m2": p["area_m2"]}


def test_the_same_polygon_on_the_picker_endpoint(job):
    p = register((0, 0, 20, 15))
    r = job.get("/api/raster/stats", params={"path": str(job.folder / "field_202103_class.tif"), "poly": p["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["counts"] == {"0": 100, "1": 50} and r.json()["polygon"]["id"] == p["id"]


def test_always_excluded_codes_stay_excluded_and_coverage_follows_what_is_shown(job):
    p = register((28, 18, 38, 27))
    d = stats(job, poly=p["id"]).json()
    assert d["counts"] == {"1": 24} and d["total"] == 24      # the 5x5 block of class 2 is not counted
    assert d["polygon_pixels"] == 90 and d["coverage"] == pytest.approx(24 / 90)
    assert d["nodata"] == 41                                   # off-raster and nodata pixels inside only


def test_without_poly_the_response_is_what_it_was(job):
    d = stats(job).json()
    assert set(d) == {"counts", "nodata", "total"}


def test_unknown_or_malformed_polygon_id_is_404_and_flagged(job):
    for pid in ("0123456789abcdef", "nonsense"):
        r = stats(job, poly=pid)
        assert r.status_code == 404 and r.headers["x-polygon-problem"] == "unknown"
        assert "polygon" in r.json()["detail"]
    r = job.get("/api/raster/stats", params={"path": str(job.folder / "field_202103_class.tif"), "poly": "0123456789abcdef"})
    assert r.status_code == 404 and r.headers["x-polygon-problem"] == "unknown"


def test_a_polygon_smaller_than_a_pixel_is_422_with_the_reason(job):
    p = register((10.1, 10.1, 10.4, 10.4))
    r = stats(job, poly=p["id"])
    assert r.status_code == 422 and r.json()["detail"] == "polygon is smaller than a map pixel"
    assert r.headers["x-polygon-problem"] == "too-small"


def test_a_polygon_off_the_map_gives_zero_coverage(job):
    p = register((100, 100, 110, 110))
    d = stats(job, poly=p["id"]).json()
    assert d["coverage"] == 0 and d["total"] == 0 and d["polygon_pixels"] == 100


def test_an_unreadable_map_fails_only_that_months_polygon_stats(job):
    p = register((0, 0, 20, 15))
    (job.folder / "field_202104_class.tif").write_bytes(b"junk")
    assert stats(job, "202104", poly=p["id"]).status_code == 422
    assert stats(job, "202103", poly=p["id"]).status_code == 200


def test_clipped_counts_are_cached_per_raster_and_polygon_and_leave_the_whole_map_cache_alone(job, monkeypatch):
    p, q = register((0, 0, 20, 15)), register((0, 0, 10, 10))
    cls = job.folder / "field_202103_class.tif"
    whole = stats(job).json()
    whole_file = classmap.cache_path(cls)
    before = whole_file.read_bytes()

    first = stats(job, poly=p["id"]).json()
    assert whole_file.read_bytes() == before
    assert len(list(whole_file.parent.glob(f"{whole_file.name.split('.')[0]}*"))) == 2

    def boom(*a, **k):
        raise AssertionError("served from cache expected")
    with monkeypatch.context() as m:
        m.setattr(classmap, "count_classes_in_polygon", boom)
        assert stats(job, poly=p["id"]).json() == first      # stepping back to a month: from the cache
        assert stats(job).json() == whole
    assert stats(job, poly=q["id"]).json()["polygon_pixels"] == 100     # another polygon counts afresh


def test_a_damaged_polygon_cache_is_recounted(job):
    p = register((0, 0, 20, 15))
    cls = job.folder / "field_202103_class.tif"
    good = stats(job, poly=p["id"]).json()
    f = rasters.derived_file(rasters.locate(cls), f".counts.{p['id']}.json")
    f.write_text("{not json")
    assert stats(job, poly=p["id"]).json() == good
