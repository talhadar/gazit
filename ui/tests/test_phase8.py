"""Result viewer: rendering of class maps and imagery to Web-Mercator PNGs, and the viewer routes.

Synthetic rasters in a temporary job folder; no network, no browser.
"""
import io
import json
import shutil

import numpy as np
from landcover.paths import storage
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
rasterio = pytest.importorskip("rasterio")
from affine import Affine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio.warp import transform  # noqa: E402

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


def test_yearly_human_made_is_visible_counted_and_inspectable(job):
    before = np.asarray(png(job, "202103", "class"))
    assert not ((before[..., :3] == COLORS[2]).all(-1) & (before[..., 3] == 255)).any()
    before_version = job.get(f"/api/jobs/{job.job_id}/viewer").json()["months"][0]["v"]
    path = str(job.folder / "field_202103_class.tif")
    before_raster_version = job.get("/api/raster/viewer", params={"path": path}).json()["months"][0]["v"]
    store = job.svc.get().store
    j = store.load(job.job_id)
    j["model"]["kind"] = "yearly"
    j["model"]["classes"]["2"] = "human_made"
    store.save(j)
    base = f"/api/jobs/{job.job_id}"
    viewer = job.get(f"{base}/viewer").json()
    assert viewer["months"][0]["v"] != before_version
    legend = {r["code"]: r for r in viewer["legend"]}
    assert legend[2]["name"] == "human_made"
    image = np.asarray(png(job, "202103", "class"))
    assert ((image[..., :3] == COLORS[2]).all(-1) & (image[..., 3] == 255)).any()
    stats = job.get(f"{base}/stats/202103").json()
    assert stats["counts"]["2"] == 25
    lon, lat = transform("EPSG:32636", "EPSG:4326",
                         [ORIGIN[0] + 325], [ORIGIN[1] - 225])
    pixel = job.get(f"{base}/inspect/202103", params={"lat": lat[0], "lng": lon[0]}).json()
    assert pixel["class"] == {"code": 2, "name": "human_made"}
    comparison = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103",
                                                  "b": f"job:{job.job_id}/202104"}).json()
    assert next(row for row in comparison["classes"] if row["code"] == 2)["from"]["pixels"] == 25
    assert 2 in comparison["transitions"]["codes"]
    raster_viewer = job.get("/api/raster/viewer", params={"path": path}).json()
    assert raster_viewer["months"][0]["v"] != before_raster_version
    assert 2 in {r["code"] for r in raster_viewer["legend"]}
    assert job.get("/api/raster/stats", params={"path": path}).json()["counts"]["2"] == 25
    result = job.get("/api/raster/inspect", params={"path": path, "lat": lat[0], "lng": lon[0]}).json()
    assert result["class"] == {"code": 2, "name": "human_made"}
    response = job.get("/api/raster/render/class.png", params={"path": path})
    assert response.status_code == 200
    raster_image = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGBA"))
    assert ((raster_image[..., :3] == COLORS[2]).all(-1) & (raster_image[..., 3] == 255)).any()


def test_mixed_model_comparison_excludes_human_made_on_both_sides(job):
    store = job.svc.get().store
    yearly = store.load(job.job_id)
    original_model = dict(yearly["model"])
    yearly["model"]["kind"] = "yearly"
    store.save(yearly)
    other = store.create({"type": "Feature", "geometry": None, "properties": {}}, yearly["plan"],
                         name="field", config="x.yaml", model=original_model)
    folder = store.folder(other["id"]).local_path()
    write_class(folder / "field_202103_class.tif")
    other["months"][0]["status"] = "done"
    other["months"][0]["outputs"] = {"class_map": "field_202103_class.tif"}
    store.save(other)
    result = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103",
                                             "b": f"job:{other['id']}/202103"}).json()
    assert "2" not in result["from"]["counts"] and "2" not in result["to"]["counts"]
    assert 2 not in result["transitions"]["codes"]
    assert all(row["code"] != 2 for row in result["classes"])
    assert any("excluded from both sides" in warning for warning in result["warnings"])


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


def test_sentinel_overlay_uses_true_colour_class_bounds_and_quality(job):
    path = job.folder / "field_202103.tif"
    with rasterio.open(path, "r+") as src:
        rgb = np.broadcast_to(np.array([0, 750, 3000], dtype=np.int16)[:, None, None], (3, H, W)).copy()
        src.write(rgb, indexes=[1, 2, 3])
        src.write(np.full((H, W), 9, np.int16), 6)
    endpoint = f"/api/jobs/{job.job_id}/imagery/202103"
    response = job.get(endpoint)
    assert response.status_code == 200 and response.headers["X-Sentinel-Source"] == "legacy"
    preview = Image.open(io.BytesIO(response.content))
    assert preview.size == png(job, "202103", "class").size
    rgba = np.asarray(preview)
    assert (rgba[..., 3] == 0).any()
    np.testing.assert_array_equal(np.unique(rgba[rgba[..., 3] == 255, :3], axis=0), [[255, 128, 0]])
    lon, lat = transform("EPSG:32636", "EPSG:4326", [ORIGIN[0] + 65], [ORIGIN[1] - 205])
    assert job.get(endpoint, params={"lat": lat[0], "lng": lon[0]}).json() == {
        "quality": {"value": 1, "label": "fallback"}, "day": 9, "date": "2021-03-09",
    }
    picked = job.get("/api/raster/imagery", params={"path": str(job.folder / "field_202103_class.tif")})
    assert picked.content == response.content


def test_yearly_input_imagery_never_substitutes_another_month(job, tmp_path):
    from landcover.aoi import Aoi, select_tiles
    from landcover.classify_month import classify_month
    from landcover.paths import composite_path

    from tests.test_classify_month import AOI, fake_predictor, write_tile

    store = job.svc.get().store
    j = store.load(job.job_id)
    j["model"]["kind"] = "yearly"
    tiles = select_tiles(AOI).selected
    j["tiles"] = [tile.name for tile in tiles]
    store.save(j)
    (job.folder / "aoi.geojson").write_text(json.dumps(Aoi(AOI).geojson()))
    tile_image = write_tile(tmp_path)
    classify_month(AOI, tiles, 2021, 3, job.folder, "field", fake_predictor([]),
                   composite_for=lambda *_: tile_image)
    viewer = job.get(f"/api/jobs/{job.job_id}/viewer").json()
    months = viewer["months"][0]["imagery_months"]
    assert len(months) == 12 and months[0] == "202004" and months[-1] == "202103"

    endpoint = f"/api/jobs/{job.job_id}/imagery/202103"
    assert job.get(endpoint).headers["X-Sentinel-Source"] == "saved"
    assert job.get(endpoint, params={"input_month": "202104"}).status_code == 422
    unavailable = job.get(endpoint, params={"input_month": "202102"})
    assert unavailable.status_code == 404 and "tile composites" in unavailable.json()["detail"]
    for tile in tiles:
        with composite_path(tile.name, 2021, 2).write() as dest:
            shutil.copyfile(tile_image, dest)
    response = job.get(endpoint, params={"input_month": "202102"})
    assert response.status_code == 200 and response.headers["X-Sentinel-Source"] == "reconstructed"
    assert Image.open(io.BytesIO(response.content)).size == png(job, "202103", "class").size
    lon, lat = AOI.representative_point().coords[0]
    sample = job.get(endpoint, params={"input_month": "202102", "lat": lat, "lng": lon})
    assert sample.json()["date"] == "2021-02-07"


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
    for ident in ("v-month", "v-alpha", "v-blink", "v-sentinel", "v-sentinel-month", "legend-list", "v-close"):
        assert f'id="{ident}"' in html
    assert 'id="v-alpha"' in html and 'value="60"' in html           # alpha defaults to 60%
    js = job.get("/static/app.js").text
    assert "ALPHA_STEP = 10" in js


def test_job_month_rows_tag_reused_months(job):
    js = job.get("/static/app.js").text
    assert 'm.reused' in js and '"tag-reused"' in js and '"reused"' in js
    assert ".tag-reused" in job.get("/static/app.css").text
