"""Result viewer: rendering of class maps and imagery to Web-Mercator PNGs, and the viewer routes.

Synthetic rasters in a temporary job folder; no network, no browser.
"""
import json

import numpy as np
from landcover.paths import storage
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
rasterio = pytest.importorskip("rasterio")
from affine import Affine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from landcover_ui import app as app_mod  # noqa: E402
from landcover_ui import render  # noqa: E402

W, H = 40, 30
ORIGIN = (700000.0, 3600000.0)        # UTM 36N, near 33.0 N 35.0 E
COLORS = {0: (10, 20, 200), 1: (20, 200, 20), 2: (200, 20, 20), 3: (150, 150, 150)}


def write_class(path, *, with_colormap=True, extra=None):
    arr = np.full((H, W), 255, np.uint8)
    arr[5:25, 5:35] = 1
    arr[5:15, 5:15] = 0
    arr[20:25, 30:35] = 2
    if extra is not None:
        arr[extra] = 4
    prof = dict(driver="GTiff", dtype="uint8", count=1, height=H, width=W, crs="EPSG:32636",
                transform=Affine(10, 0, ORIGIN[0], 0, -10, ORIGIN[1]), nodata=255)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr, 1)
        if with_colormap:
            cm = dict(COLORS)
            cm[4] = (150, 20, 20, 255) if False else (150, 20, 20)
            dst.write_colormap(1, {k: (*v, 255) for k, v in cm.items()})
    return arr


def write_image(path):
    rng = np.random.default_rng(1)
    stack = np.zeros((7, H, W), np.int16)
    stack[:5] = rng.integers(200, 3000, (5, H, W))
    stack[6] = 0
    stack[6, :, :5] = 2           # nodata strip on the left
    stack[6, :, 5:8] = 1          # fallback strip
    stack[:5, :, :5] = 0
    prof = dict(driver="GTiff", dtype="int16", count=7, height=H, width=W, crs="EPSG:32636",
                transform=Affine(10, 0, ORIGIN[0], 0, -10, ORIGIN[1]))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(stack)


@pytest.fixture()
def job(tmp_path, monkeypatch):
    svc = app_mod.Services(executor=lambda *a: 0, checker=lambda p: {"ok": True, "message": "ok"})
    with TestClient(app_mod.create_app(svc)) as c:
        s = svc.get()
        rect = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
            [35.20, 32.55], [35.30, 32.55], [35.30, 32.65], [35.20, 32.65], [35.20, 32.55]]]}}
        plan = {"projection": {"epsg": 32636}, "tiles": {"selected": [{"tile": "36SYC"}]},
                "months": [{"year": 2021, "month": 3}, {"year": 2021, "month": 4}, {"year": 2021, "month": 5}]}
        j = s.store.create(rect, plan, name="field", config="x.yaml",
                           model={"id": "v2_new", "run": "r", "classes": {"0": "water", "1": "agri", "2": "human", "3": "other"}},
                           options={"refine": False})
        folder = s.store.folder((j["id"])).local_path()
        for m, status in zip(j["months"], ("done", "partial", "failed")):
            m["status"] = status
        for m in j["months"][:2]:
            stem = f"field_{m['year']}{m['month']:02d}"
            write_class(folder / f"{stem}_class.tif")
            write_image(folder / f"{stem}.tif")
            m["outputs"] = {"image": f"{stem}.tif", "class_map": f"{stem}_class.tif"}
        j["months"][1]["attention"] = True
        s.store.save(j)
        c.job_id, c.folder, c.svc = j["id"], folder, svc
        yield c


def png(c, ym, kind, **params):
    r = c.get(f"/api/jobs/{c.job_id}/render/{ym}/{kind}.png", params=params)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    import io
    return Image.open(io.BytesIO(r.content)).convert("RGBA")


def test_viewer_lists_only_finished_months_with_bounds_and_legend(job):
    v = job.get(f"/api/jobs/{job.job_id}/viewer").json()
    assert [m["key"] for m in v["months"]] == ["202103", "202104"]     # the failed month has no output
    assert v["months"][1]["attention"] is True and "has_image" not in v["months"][0]
    (s, w), (n, e) = v["months"][0]["bounds"]
    assert 32 < s < n < 34 and 34 < w < e < 36
    legend = {r["code"]: r for r in v["legend"]}
    assert set(legend) == {0, 1, 3}      # class 2 (human_made) is never listed
    assert legend[1]["name"] == "agri" and legend[1]["color"] == list(COLORS[1])   # colours come from the raster


def test_refined_classes_join_the_legend_with_their_names(job, tmp_path):
    from tests.conftest import make_run
    run = make_run("stage2", {"output_codes": {"building": 4, "other_human_made": 5}})
    j = job.svc.get().store.load(job.job_id)
    j["model"]["refine_run"], j["options"] = run.name, {"refine": True}
    job.svc.get().store.save(j)
    v = job.get(f"/api/jobs/{job.job_id}/viewer").json()
    rows = {r["code"]: r for r in v["legend"]}
    assert rows[4]["name"] == "building" and rows[4]["refined"] is True
    assert rows[4]["color"] == [150, 20, 20]          # colour of the raster's own table
    assert rows[5]["name"] == "other_human_made"
    assert v["refined"] is True


def test_class_png_colours_and_transparent_nodata(job):
    im = np.asarray(png(job, "202103", "class"))
    assert im.shape[2] == 4
    assert im[..., 3].min() == 0 and im[..., 3].max() == 255        # nodata ring is transparent
    assert im[0, 0, 3] == 0 and im[-1, -1, 3] == 0                  # corners of the warped grid are empty
    opaque = im[im[..., 3] == 255][:, :3]
    seen = {tuple(p) for p in np.unique(opaque, axis=0)}
    assert seen <= set(COLORS.values())                             # no blended colours: nearest neighbour
    assert COLORS[1] in seen and COLORS[0] in seen


def test_hiding_a_class_makes_it_transparent(job):
    full = np.asarray(png(job, "202103", "class"))
    hid = np.asarray(png(job, "202103", "class", hide="1"))
    assert full.shape == hid.shape
    green = lambda a: ((a[..., :3] == COLORS[1]).all(-1) & (a[..., 3] == 255)).sum()    # noqa: E731
    assert green(full) > 0 and green(hid) == 0
    still = ((hid[..., :3] == COLORS[0]).all(-1) & (hid[..., 3] == 255)).sum()
    assert still > 0                                                # other classes stay


def test_images_cannot_be_rendered(job):
    assert job.get(f"/api/jobs/{job.job_id}/render/202103/image.png").status_code == 404
    with pytest.raises(render.RenderError):
        render.render_png(job.folder / "field_202103.tif", "image")


def test_resolution_is_capped_and_results_are_cached(job):
    src = job.folder / "field_202103_class.tif"
    out = render.render_png(src, "class", max_px=16)
    assert max(Image.open(out).size) <= 16
    full = render.render_png(src, "class")
    mtime = full.stat().st_mtime_ns
    assert render.render_png(src, "class") == full and full.stat().st_mtime_ns == mtime     # served from cache
    assert not list(src.parent.glob("*.png"))                                               # not beside the source
    assert storage().resolved_cache_root in full.parents                                    # in the cache area
    src.write_bytes(src.read_bytes() + b"\0")                                               # new identity (size)
    assert render.render_png(src, "class") != full


def test_bare_class_map_gets_stable_fallback_colours(tmp_path):
    p = tmp_path / "bare_class.tif"
    write_class(p, with_colormap=False)
    a = np.asarray(Image.open(render.render_png(p, "class")).convert("RGBA"))
    assert len({tuple(x) for x in a[a[..., 3] == 255][:, :3]}) == 2      # class 2 is not drawn


def test_bad_requests(job):
    base = f"/api/jobs/{job.job_id}/render"
    assert job.get(f"{base}/2021-03/class.png").status_code == 404
    assert job.get(f"{base}/202112/class.png").status_code == 404          # not part of the job
    assert job.get(f"{base}/202105/class.png").status_code == 404          # failed month: no output
    assert job.get(f"{base}/202103/probability.png").status_code == 404
    assert job.get(f"{base}/202103/class.png", params={"hide": "a,b"}).status_code == 422
    assert job.get(f"{base}/202103/class.png", params={"hide": "300"}).status_code == 422
    assert job.get("/api/jobs/nope/viewer").status_code == 404


def test_outputs_outside_the_job_folder_are_never_read(job):
    s = job.svc.get()
    j = s.store.load(job.job_id)
    j["months"][0]["outputs"]["class_map"] = "../../etc/passwd"
    s.store.save(j)
    assert [m["key"] for m in job.get(f"/api/jobs/{job.job_id}/viewer").json()["months"]] == ["202104"]


def test_page_ships_the_viewer_controls(job):
    html = job.get("/").text
    for ident in ("v-month", "v-alpha", "v-blink", "legend-list", "v-close"):
        assert f'id="{ident}"' in html
    assert 'id="v-alpha"' in html and 'value="60"' in html           # alpha defaults to 60%
    js = job.get("/static/app.js").text
    assert "ALPHA_STEP = 10" in js and "Sentinel-2" not in js and '"s2"' not in js


def test_job_month_rows_tag_reused_months(job):
    js = job.get("/static/app.js").text
    assert 'm.reused' in js and '"tag-reused"' in js and '"reused"' in js
    assert ".tag-reused" in job.get("/static/app.css").text
