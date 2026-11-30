"""Pixel inspector and file picker. Synthetic rasters in temporary folders; no network, no browser."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
rasterio = pytest.importorskip("rasterio")
from affine import Affine  # noqa: E402
from rasterio.warp import transform  # noqa: E402

from ui.tests.test_phase8 import COLORS, H, ORIGIN, W, job, write_class  # noqa: E402,F401  (job is a fixture)

DAY = 17


def write_image_with_days(path, *, day=DAY):
    stack = np.zeros((7, H, W), np.int16)
    stack[:5] = 1500
    stack[5] = day
    stack[6] = 0
    stack[6, :, :5] = 2           # no data
    stack[6, :, 5:8] = 1          # fallback
    stack[5, :, :5] = 0
    prof = dict(driver="GTiff", dtype="int16", count=7, height=H, width=W, crs="EPSG:32636",
                transform=Affine(10, 0, ORIGIN[0], 0, -10, ORIGIN[1]))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(stack)


def lonlat(row, col):
    """Centre of a pixel of the fixture grid as (lat, lng)."""
    x, y = ORIGIN[0] + (col + 0.5) * 10, ORIGIN[1] - (row + 0.5) * 10
    lons, lats = transform("EPSG:32636", "EPSG:4326", [x], [y])
    return lats[0], lons[0]


def inspect(c, row, col, base=None, **extra):
    lat, lng = lonlat(row, col)
    url = base or f"/api/jobs/{c.job_id}/inspect/202103"
    r = c.get(url, params={"lat": lat, "lng": lng, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def write_quality_raster(path, *, day=DAY):
    """The slim 2-band raster of new jobs: band 1 day, band 2 quality; same pixel pattern as the 7-band image."""
    stack = np.zeros((2, H, W), np.uint8)
    stack[0] = day
    stack[1, :, :5] = 2
    stack[1, :, 5:8] = 1
    stack[0, :, :5] = 0
    prof = dict(driver="GTiff", dtype="uint8", count=2, height=H, width=W, crs="EPSG:32636",
                transform=Affine(10, 0, ORIGIN[0], 0, -10, ORIGIN[1]))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(stack)


@pytest.fixture()
def withdays(job):
    write_image_with_days(job.folder / "field_202103.tif")
    return job


# ------------------------------------------------------------------------------------------ inspector
def test_clean_pixel_reports_class_quality_and_date(withdays):
    r = inspect(withdays, 20, 20)
    assert r["inside"] is True
    assert r["class"] == {"code": 1, "name": "agri"}
    assert r["quality"] == {"value": 0, "label": "clean"}
    assert r["day"] == DAY and r["date"] == "2021-03-17"
    assert r["pixel"] == [20, 20]
    assert len(r["outline"]) == 4                       # the pixel's footprint, for the map


def test_new_style_job_reads_quality_and_date_from_the_slim_raster(job):
    s = job.svc.get()
    j = s.store.load(job.job_id)
    for m in j["months"]:
        if m["outputs"].get("image"):
            (job.folder / m["outputs"].pop("image")).unlink(missing_ok=True)
            write_quality_raster(job.folder / f"field_{m['year']}{m['month']:02d}_quality.tif")
            m["outputs"]["quality"] = f"field_{m['year']}{m['month']:02d}_quality.tif"
    s.store.save(j)
    r = inspect(job, 20, 6)
    assert r["class"]["name"] == "agri" and r["quality"] == {"value": 1, "label": "fallback"}
    assert r["date"] == "2021-03-17"
    r = inspect(job, 10, 2)
    assert r["quality"]["label"] == "no data" and r["date"] is None


def test_fallback_pixel_is_identifiable(withdays):
    r = inspect(withdays, 20, 6)                        # inside the fallback strip, but classified
    assert r["class"]["name"] == "agri"
    assert r["quality"] == {"value": 1, "label": "fallback"}
    assert r["date"] == "2021-03-17"


def test_nodata_pixel_has_no_class_and_no_date(withdays):
    r = inspect(withdays, 10, 2)
    assert r["inside"] is True and r["class"] is None
    assert r["quality"]["label"] == "no data" and r["day"] is None and r["date"] is None


def test_click_off_the_raster_is_reported_not_an_error(withdays):
    r = withdays.get(f"/api/jobs/{withdays.job_id}/inspect/202103", params={"lat": 10.0, "lng": 40.0})
    assert r.status_code == 200 and r.json()["inside"] is False


def test_refined_codes_are_named(withdays, tmp_path):
    from tests.conftest import make_run
    run = make_run("stage2", {"output_codes": {"building": 4}})
    s = withdays.svc.get()
    j = s.store.load(withdays.job_id)
    j["model"]["refine_run"], j["options"] = run.name, {"refine": True}
    s.store.save(j)
    cls = withdays.folder / "field_202103_class.tif"
    with rasterio.open(cls, "r+") as dst:
        a = dst.read(1)
        a[20, 20] = 4
        dst.write(a, 1)
    assert inspect(withdays, 20, 20)["class"] == {"code": 4, "name": "building"}


def test_bad_inspect_requests(withdays):
    base = f"/api/jobs/{withdays.job_id}/inspect"
    assert withdays.get(f"{base}/202103", params={"lat": 95, "lng": 35}).status_code == 422
    assert withdays.get(f"{base}/202103", params={"lat": "x", "lng": 35}).status_code == 422
    assert withdays.get(f"{base}/202112", params={"lat": 32.6, "lng": 35.2}).status_code == 404
    assert withdays.get(f"{base}/202105", params={"lat": 32.6, "lng": 35.2}).status_code == 404   # failed month
    assert withdays.get("/api/jobs/nope/inspect/202103", params={"lat": 1, "lng": 1}).status_code == 404


# ------------------------------------------------------------------------------------------ picker
@pytest.fixture()
def picker_env(withdays, tmp_path, monkeypatch):
    from landcover.paths import local_dir
    runs = local_dir("predictions")
    (runs / "old_run").mkdir(parents=True)
    write_class(runs / "old_run" / "scene_202007_class.tif")
    write_image_with_days(runs / "old_run" / "scene_202007.tif", day=3)
    write_class(runs / "old_run" / "lonely_class.tif")                       # no image next to it
    (runs / "old_run" / "notes.txt").write_text("not a raster")
    (runs / "old_run" / "prob.tif").write_bytes(b"not really a tiff")
    withdays.runs = runs
    withdays.outside = tmp_path / "outside_class.tif"
    write_class(withdays.outside)
    return withdays


def _maps(c):
    d = c.get("/api/class-maps").json()
    return d, {m["name"]: m for g in d["groups"] for m in g["maps"]}


def test_listing_shows_class_maps_only(picker_env):
    d, names = _maps(picker_env)
    assert {"scene_202007_class.tif", "lonely_class.tif", "field_202103_class.tif"} <= set(names)
    assert not {"scene_202007.tif", "field_202103.tif"} & set(names)         # images are never listed
    assert "prob.tif" not in names and "outside_class.tif" not in names
    m = names["scene_202007_class.tif"]
    assert m["root"] in ("runs", "data") and m["month"] == "2020-07" and m["job"].endswith("old_run") and m["bytes"] > 0
    assert not any(".render." in n for n in names)           # cached PNGs are never listed
    assert picker_env.get("/api/rasters").status_code in (404, 405)


def test_area_name_is_the_text_before_year_and_month():
    from pathlib import Path
    from landcover_ui.picker import area_name
    assert area_name(Path("field_202103_class.tif")) == "field"
    assert area_name(Path("Jezreel valley_202012_class.tif")) == "Jezreel valley"
    assert area_name(Path("lonely_class.tif")) == "lonely"


def test_same_area_from_several_jobs_is_one_group_sorted_by_month(picker_env):
    for folder, ym in (("job_b", "202105"), ("job_c", "202103"), ("job_a", "202101")):
        (picker_env.runs / folder).mkdir()
        write_class(picker_env.runs / folder / f"field_{ym}_class.tif")
    d, _ = _maps(picker_env)
    g = next(g for g in d["groups"] if g["area"] == "field")
    months = [m["month"] for m in g["maps"]]
    assert months == sorted(months) and {"2021-01", "2021-03", "2021-05"} <= set(months)
    assert {"job_a", "job_b", "job_c"} <= {m["job"] for m in g["maps"]}
    assert sum(1 for g in d["groups"] if g["area"] == "field") == 1


def _field(env, ym, folder):
    (env.runs / folder).mkdir(exist_ok=True)
    p = env.runs / folder / f"field_{ym}_class.tif"
    write_class(p)
    return str(p)


def test_multi_load_is_chronological_and_marks_duplicate_months(picker_env):
    late, early, dup = _field(picker_env, "202106", "j1"), _field(picker_env, "202101", "j2"), _field(picker_env, "202106", "j3")
    r = picker_env.get("/api/raster/viewer", params=[("path", late), ("path", early), ("path", dup)])
    assert r.status_code == 200
    v = r.json()
    assert v["multi"] and v["name"] == "field"
    assert [m["path"] for m in v["months"]][0] == early
    assert [(m["year"], m["month"]) for m in v["months"]] == [(2021, 1), (2021, 6), (2021, 6)]
    labels = [m["label"] for m in v["months"]]
    assert labels[0] == "Jan 2021" and labels[1] != labels[2] and "j1" in labels[1] + labels[2]
    assert len({m["key"] for m in v["months"]}) == 3


def test_multi_load_refuses_mixed_areas_and_undated_files(picker_env):
    a = _field(picker_env, "202101", "j1")
    other = str(picker_env.runs / "old_run" / "scene_202007_class.tif")
    assert picker_env.get("/api/raster/viewer", params=[("path", a), ("path", other)]).status_code == 422
    lonely = str(picker_env.runs / "old_run" / "lonely_class.tif")
    assert picker_env.get("/api/raster/viewer", params=[("path", a), ("path", lonely)]).status_code == 422
    assert picker_env.get("/api/raster/viewer").status_code == 422


def test_multi_load_rejects_any_path_outside_the_folders(picker_env):
    a = _field(picker_env, "202101", "j1")
    r = picker_env.get("/api/raster/viewer", params=[("path", a), ("path", str(picker_env.outside))])
    assert r.status_code == 403


def test_open_class_map_shows_only_the_class_layer(picker_env):
    path = str(picker_env.runs / "old_run" / "scene_202007_class.tif")
    v = picker_env.get("/api/raster/viewer", params={"path": path}).json()
    m = v["months"][0]
    assert v["id"] is None and v["path"].endswith("scene_202007_class.tif")
    assert m["has_class"] and "has_image" not in m and m["label"] == "Jul 2020"   # sibling image is not pulled in
    (s, w), (n, e) = m["bounds"]
    assert 32 < s < n < 34 and 34 < w < e < 36
    assert {r["code"] for r in v["legend"]} == {0, 1}     # no job.json: generic names from the colour table
    assert v["legend"][1]["color"] == list(COLORS[1])
    r = picker_env.get("/api/raster/render/class.png", params={"path": path})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert picker_env.get("/api/raster/render/image.png", params={"path": path}).status_code == 404
    hid = picker_env.get("/api/raster/render/class.png", params={"path": path, "hide": "1"})
    assert hid.status_code == 200 and hid.content != r.content


def test_an_image_cannot_be_opened(picker_env):
    path = str(picker_env.runs / "old_run" / "scene_202007.tif")
    for route in ("viewer", "inspect", "render/class.png"):
        r = picker_env.get(f"/api/raster/{route}", params={"path": path, "lat": 32.6, "lng": 35.2})
        assert r.status_code == 422, route


def test_class_map_without_image_and_inspection_of_it(picker_env):
    path = str(picker_env.runs / "old_run" / "lonely_class.tif")
    assert picker_env.get("/api/raster/viewer", params={"path": path}).json()["months"][0]["has_class"]
    r = inspect(picker_env, 20, 20, base="/api/raster/inspect", path=path)
    assert r["class"]["code"] == 1 and r["quality"] is None and r["date"] is None


def test_inspecting_a_picked_file_reads_quality_and_date(picker_env):
    path = str(picker_env.runs / "old_run" / "scene_202007_class.tif")
    r = inspect(picker_env, 20, 6, base="/api/raster/inspect", path=path)
    assert r["class"]["code"] == 1 and r["quality"]["label"] == "fallback" and r["date"] == "2020-07-03"


def test_a_job_output_opens_with_the_job_class_names(picker_env):
    path = str(picker_env.folder / "field_202103_class.tif")
    (picker_env.folder / "job.json").exists()
    v = picker_env.get("/api/raster/viewer", params={"path": path}).json()
    assert {r["name"] for r in v["legend"]} == {"water", "agri", "other"}


def test_paths_outside_the_two_folders_are_rejected(picker_env, tmp_path):
    get = lambda p, route="viewer": picker_env.get(f"/api/raster/{route}", params={"path": p, "lat": 1, "lng": 1})  # noqa: E731
    out = str(picker_env.outside)
    for route in ("viewer", "inspect", "render/class.png"):
        assert get(out, route).status_code == 403, route
    sneaky = str(picker_env.runs / "old_run" / ".." / ".." / ".." / ".." / "outside_class.tif")
    assert get(sneaky).status_code == 403                                  # ``..`` is resolved before the check
    assert get(str(tmp_path / "data" / ".." / "outside_class.tif")).status_code == 403
    assert get("C:\\Windows\\System32\\config\\SAM").status_code in (403, 404, 422)
    assert get(str(picker_env.runs / "old_run" / "notes.txt")).status_code == 422
    assert get(str(picker_env.runs / "old_run" / "nope_class.tif")).status_code == 404
    assert get(str(picker_env.runs / "old_run" / "prob.tif")).status_code == 422     # tif by name, not a raster
    assert get("").status_code == 422


def test_a_link_pointing_out_of_the_folders_is_rejected(picker_env):
    link = picker_env.runs / "old_run" / "escape_class.tif"
    try:
        link.symlink_to(picker_env.outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted here")
    assert picker_env.get("/api/raster/viewer", params={"path": str(link)}).status_code == 403


def test_page_ships_the_picker_and_inspector(picker_env):
    html = picker_env.get("/").text
    for ident in ("tab-stats", "view-stats", "pk-groups", "pk-filter", "pk-refresh", "pk-load"):
        assert f'id="{ident}"' in html
    assert "pk-kinds" not in html and "data-kind" not in html
    js = picker_env.get("/static/app.js").text
    assert "/api/class-maps" in js and "/api/raster/viewer" in js and "/inspect" in js and "q-chip" in js


def test_picker_pairs_class_map_with_quality_raster_then_legacy_image(tmp_path):
    from landcover_ui import picker
    write_class(tmp_path / "a_202103_class.tif")
    write_image_with_days(tmp_path / "a_202103.tif")
    pair = lambda: picker.class_and_image(tmp_path / "a_202103_class.tif")[1].local_path()    # noqa: E731
    assert pair() == tmp_path.resolve() / "a_202103.tif"
    write_quality_raster(tmp_path / "a_202103_quality.tif")
    assert pair() == tmp_path.resolve() / "a_202103_quality.tif"
    assert picker.classify(tmp_path / "a_202103_quality.tif") == "image"
