"""Phase 3: per-class pixel counts (analysis module and routes)."""
import numpy as np
import pytest
import rasterio
from affine import Affine
from fastapi.testclient import TestClient

from landcover_ui import app as app_mod
from landcover_ui import classmap

from ui.tests.test_phase8 import job, write_class, H, W  # noqa: F401  (fixture reuse)


def write_arr(path, arr, nodata=255, dtype="uint8", count=1):
    prof = dict(driver="GTiff", dtype=dtype, count=count, height=arr.shape[-2], width=arr.shape[-1], crs="EPSG:32636",
                transform=Affine(10, 0, 700000, 0, -10, 3600000), nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr if count > 1 else arr, *( [] if count > 1 else [1]))
    return path


def test_counts_nodata_and_unknown_codes(tmp_path):
    a = np.full((10, 20), 255, np.uint8)
    a[:5, :10] = 1
    a[5:, :4] = 7
    a[0, 19] = 0
    r = classmap.count_classes(write_arr(tmp_path / "m.tif", a))
    assert r["counts"] == {0: 1, 1: 50, 7: 20}
    assert r["total"] == 71 and r["nodata"] == 200 - 71


def test_blocks_give_the_same_answer(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 6, (37, 53), dtype=np.uint8)
    a[rng.random(a.shape) < .2] = 255
    p = write_arr(tmp_path / "m.tif", a)
    assert classmap.count_classes(p, block_pixels=100) == classmap.count_classes(p)
    assert classmap.count_classes(p, block_pixels=1)["total"] == int((a != 255).sum())


def test_a_corrupt_file_is_a_class_map_error(tmp_path):
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(classmap.ClassMapError):
        classmap.count_classes(bad)


def test_job_stats_route(job):
    r = job.get(f"/api/jobs/{job.job_id}/stats/202103")
    assert r.status_code == 200
    d = r.json()
    assert d["counts"] == {"0": 100, "1": 475}      # class 2 (human_made, 5x5) is excluded everywhere
    assert d["total"] == 575 and d["nodata"] == W * H - 600
    assert job.get(f"/api/jobs/{job.job_id}/stats/202105").status_code == 404
    assert job.get(f"/api/jobs/{job.job_id}/stats/bad").status_code == 404


def test_corrupt_map_fails_only_that_request(job):
    (job.folder / "field_202104_class.tif").write_bytes(b"junk")
    assert job.get(f"/api/jobs/{job.job_id}/stats/202104").status_code == 422
    assert job.get(f"/api/jobs/{job.job_id}/stats/202103").status_code == 200


def test_raster_stats_route_is_path_guarded(job, tmp_path):
    ok = job.get("/api/raster/stats", params={"path": str(job.folder / "field_202103_class.tif")})
    assert ok.status_code == 200 and ok.json()["total"] == 575
    outside = tmp_path / "elsewhere.tif"
    write_class(outside)
    assert job.get("/api/raster/stats", params={"path": str(outside)}).status_code == 403
    img = job.folder / "field_202103.tif"
    assert job.get("/api/raster/stats", params={"path": str(img)}).status_code == 422


def test_page_ships_the_statistics_panel(job):
    html = job.get("/").text
    for ident in ("st-table", "st-body", "st-foot", "st-busy", "st-err", "st-tab-month"):
        assert f'id="{ident}"' in html


# ---- Phase 4: count cache ----

import os
from pathlib import Path


def _arr():
    a = np.full((10, 20), 255, np.uint8)
    a[:5, :10] = 1
    return a


def _spy_opens(monkeypatch):
    calls = []
    real = rasterio.open
    monkeypatch.setattr(classmap.rasterio, "open", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    return calls


def test_second_request_does_not_read_the_raster(tmp_path, monkeypatch):
    p = write_arr(tmp_path / "m.tif", _arr())
    first = classmap.cached_count_classes(p)
    assert classmap.cache_path(p).exists()
    assert not list(tmp_path.glob("*.counts.json"))        # nothing is written beside the source
    calls = _spy_opens(monkeypatch)
    assert classmap.cached_count_classes(p) == first and calls == []


def test_changed_mtime_or_size_invalidates(tmp_path, monkeypatch):
    p = write_arr(tmp_path / "m.tif", _arr())
    assert classmap.cached_count_classes(p)["counts"] == {1: 50}
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))      # touched
    calls = _spy_opens(monkeypatch)
    classmap.cached_count_classes(p)
    assert len(calls) == 1
    b = _arr()
    b[5:, :] = 3                                                           # rebuilt: new content and size
    write_arr(p, np.pad(b, ((0, 2), (0, 0)), constant_values=255))
    assert classmap.cached_count_classes(p)["counts"] == {1: 50, 3: 100}


@pytest.mark.parametrize("junk", [b"", b"{not json", b'{"version": 1}', b'{"version": 1, "mtime_ns": 0, "size": 0}'])
def test_missing_or_corrupt_cache_falls_back(tmp_path, junk):
    p = write_arr(tmp_path / "m.tif", _arr())
    classmap.cache_path(p).write_bytes(junk)
    assert classmap.cached_count_classes(p)["counts"] == {1: 50}
    assert classmap._read_cache(classmap.cache_path(p)) is not None


def test_tampered_totals_are_recounted(tmp_path):
    import json
    p = write_arr(tmp_path / "m.tif", _arr())
    classmap.cached_count_classes(p)
    c = classmap.cache_path(p)
    d = json.loads(c.read_text())
    d["result"]["total"] = 999
    c.write_text(json.dumps(d))
    assert classmap.cached_count_classes(p)["total"] == 50


def test_errors_are_not_cached(tmp_path):
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(classmap.ClassMapError):
        classmap.cached_count_classes(bad)
    assert not classmap.cache_path(bad).exists()


def test_unwritable_cache_is_harmless(tmp_path, monkeypatch):
    p = write_arr(tmp_path / "m.tif", _arr())
    monkeypatch.setattr(Path, "write_text", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
    assert classmap.cached_count_classes(p)["total"] == 50
