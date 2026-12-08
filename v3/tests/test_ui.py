"""The v3 UI: lists v3 predictions, renders a class map with the 5-class colours and legend."""
import io

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from landcover_v3 import labels  # noqa: E402
from landcover_v3.paths import prediction_path  # noqa: E402
from landcover_v3_ui import classes  # noqa: E402
from landcover_v3_ui.app import create_app  # noqa: E402
from tests.conftest import local  # noqa: E402

TILE = "36RUV"


def write_map(run="r1", year=2026, month=1, data=None):
    ref = prediction_path(run, TILE, year, month)
    data = np.array([[0, 1, 2], [3, 4, 255]], np.uint8) if data is None else data
    with ref.write() as p, rasterio.open(p, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                                         dtype="uint8", crs="EPSG:32636", transform=from_origin(500000, 3500000, 10, 10),
                                         nodata=255) as dst:
        dst.write(data, 1)
    return ref


@pytest.fixture
def client():
    return TestClient(create_app())


def test_legend_has_the_five_classes_with_distinct_colours(client):
    rows = client.get("/api/legend").json()
    assert [r["name"] for r in rows] == ["water", "agricultural", "building", "other_human_made", "other"]
    assert [r["code"] for r in rows] == [labels.WATER, labels.AGRICULTURAL, labels.BUILDING,
                                         labels.OTHER_HUMAN_MADE, labels.OTHER]
    assert len({tuple(r["color"]) for r in rows}) == 5


def test_index_and_health(client):
    assert client.get("/api/health").json()["ok"]
    assert "Landcover" in client.get("/").text
    assert client.get("/static/vendor/leaflet.js").status_code == 200


def test_lists_only_v3_prediction_maps(client):
    assert client.get("/api/class-maps").json() == []
    write_map("r1", 2026, 1)
    write_map("r1", 2026, 3)
    rows = client.get("/api/class-maps").json()
    assert [(r["run"], r["tile"], r["month"]) for r in rows] == [("r1", TILE, "2026-01"), ("r1", TILE, "2026-03")]


def test_viewer_returns_bounds_and_legend(client):
    ref = write_map()
    v = client.get("/api/class-maps/viewer", params={"map": ref.key}).json()
    (s, w), (n, e) = v["bounds"]
    assert s < n and w < e
    assert len(v["legend"]) == 5


def test_render_paints_each_class_in_its_colour_and_nodata_transparent(client):
    ref = write_map(data=np.tile(np.arange(5, dtype=np.uint8), (5, 1)))
    r = client.get("/api/class-maps/render.png", params={"map": ref.key})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    img = np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))
    seen = {tuple(px[:3]) for px in img.reshape(-1, 4) if px[3] == 255}
    assert seen == set(classes.COLOURS.values())


def test_hidden_class_is_transparent(client):
    ref = write_map(data=np.full((4, 4), labels.BUILDING, np.uint8))
    r = client.get("/api/class-maps/render.png", params={"map": ref.key, "hide": str(labels.BUILDING)})
    assert np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))[..., 3].max() == 0


def test_bad_keys_and_classes_are_rejected(client):
    assert client.get("/api/class-maps/viewer", params={"map": "../../etc/passwd"}).status_code == 422
    assert client.get("/api/class-maps/viewer", params={"map": f"r1/{TILE}/{TILE}_202601.tif"}).status_code == 404
    ref = write_map()
    assert client.get("/api/class-maps/render.png", params={"map": ref.key, "hide": "9"}).status_code == 422


def test_inspect_names_the_class_under_a_point(client):
    ref = write_map(data=np.full((4, 4), labels.AGRICULTURAL, np.uint8))
    with rasterio.open(local(ref)) as src:
        from rasterio.warp import transform
        x, y = src.transform @ (2, 2)
        (lng,), (lat,) = transform(src.crs, "EPSG:4326", [x], [y])
    r = client.get("/api/class-maps/inspect", params={"map": ref.key, "lat": lat, "lng": lng}).json()
    assert r["class"] == {"code": labels.AGRICULTURAL, "name": "agricultural"}
    far = client.get("/api/class-maps/inspect", params={"map": ref.key, "lat": 0, "lng": 0}).json()
    assert far == {"inside": False, "class": None}


# ---- mode selector and job planner (#87) ----

from pathlib import Path  # noqa: E402

from landcover_v3.paths import composite_path, composite_water_path  # noqa: E402
from landcover_v3_ui import jobs  # noqa: E402

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"


def make_run(name, mode):
    from landcover_v3.paths import artifact
    (artifact("runs", name) / "manifest.json").write_json({"mode": mode, "features": []})


def touch(ref):
    p = local(ref)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


@pytest.fixture
def calls():
    return {"build": [], "predict": []}


@pytest.fixture
def jclient(monkeypatch, calls):
    monkeypatch.setenv("LANDCOVER_V3_CONFIG", str(CONFIG))

    def build(items):
        calls["build"].append(list(items))
        for t, y, m in items:
            touch(composite_path(t, y, m))
            touch(composite_water_path(t, y, m))

    def predict(run, tile, y, m, mode):
        calls["predict"].append((run, tile, y, m, mode))
        return write_map(run, y, m)

    return TestClient(create_app(runner=jobs.JobRunner(build=build, predict=predict, threaded=False)))


def test_modes_are_single_seasonal_yearly_and_models_carry_their_mode(jclient):
    assert [m["id"] for m in jclient.get("/api/modes").json()] == ["single", "seasonal", "yearly"]
    make_run("a", "seasonal")
    make_run("b", "single")
    assert {r["run"]: r["mode"] for r in jclient.get("/api/models").json()} == {"a": "seasonal", "b": "single"}
    assert [r["run"] for r in jclient.get("/api/models", params={"mode": "single"}).json()] == ["b"]


def test_plan_endpoint_lists_the_months_each_mode_needs(jclient):
    make_run("a", "seasonal")
    body = {"tile": TILE, "month": "2026-02", "mode": "seasonal", "run": "a"}
    p = jclient.post("/api/plan", json=body).json()
    assert [c["wanted"] for c in p["composites"]] == ["2026-02", "2025-11", "2025-08", "2025-05"]
    assert len(p["build"]) == 4 and not p["reuse"]


def test_plan_rejects_a_model_of_another_mode_and_bad_input(jclient):
    make_run("a", "single")
    ok = {"tile": TILE, "month": "2026-02", "mode": "single", "run": "a"}
    assert jclient.post("/api/plan", json={**ok, "mode": "yearly"}).status_code == 422
    assert jclient.post("/api/plan", json={**ok, "run": "nope"}).status_code == 404
    assert jclient.post("/api/plan", json={**ok, "tile": "99ZZZ"}).status_code == 422
    assert jclient.post("/api/plan", json={**ok, "month": "x"}).status_code == 422


def test_job_builds_missing_composites_then_predicts_and_reruns_reuse_the_map(jclient, calls):
    make_run("a", "seasonal")
    body = {"tile": TILE, "month": "2026-02", "mode": "seasonal", "run": "a"}
    job = jclient.post("/api/jobs", json=body).json()
    done = jclient.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done" and done["reused"] is False
    assert len(calls["build"][0]) == 4 and len(calls["predict"]) == 1
    assert done["map_key"] in [m["key"] for m in jclient.get("/api/class-maps").json()]
    again = jclient.get(f"/api/jobs/{jclient.post('/api/jobs', json=body).json()['id']}").json()
    assert again["status"] == "done" and again["reused"] is True
    assert len(calls["build"]) == 1 and len(calls["predict"]) == 1


def test_seasonal_lag_without_scenes_falls_back_to_a_neighbour_month(monkeypatch, calls):
    monkeypatch.setenv("LANDCOVER_V3_CONFIG", str(CONFIG))
    no_scenes = {(TILE, 2025, 11)}

    def build(items):
        calls["build"].append(list(items))
        for t, y, m in items:
            if (t, y, m) not in no_scenes:
                touch(composite_path(t, y, m))
                touch(composite_water_path(t, y, m))

    c = TestClient(create_app(runner=jobs.JobRunner(
        build=build, predict=lambda run, t, y, m, mode: write_map(run, y, m), threaded=False)))
    make_run("a", "seasonal")
    job = c.post("/api/jobs", json={"tile": TILE, "month": "2026-02", "mode": "seasonal", "run": "a"}).json()
    done = c.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done"
    assert [(t, y, m) for t, y, m in calls["build"][1]] == [(TILE, 2025, 10)]   # M-3-1 tried after M-3 had no scenes


def test_job_fails_when_the_anchor_has_no_scenes(monkeypatch):
    monkeypatch.setenv("LANDCOVER_V3_CONFIG", str(CONFIG))
    c = TestClient(create_app(runner=jobs.JobRunner(build=lambda items: None, predict=None, threaded=False)))
    make_run("a", "single")
    job = c.post("/api/jobs", json={"tile": TILE, "month": "2026-02", "mode": "single", "run": "a"}).json()
    done = c.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "failed" and "2026-02" in done["error"]


def test_no_refine_or_parent_model_controls_remain():
    static = Path(__file__).parent.parent / "src" / "landcover_v3_ui" / "static"
    text = "".join(f.read_text().lower() for f in (static / "index.html", static / "app.js"))
    assert "refine" not in text and "parent" not in text and "stage" not in text
    assert all(m in text for m in ("single", "seasonal", "yearly")) or "/api/modes" in text


def test_seasonal_lag_falls_back_to_the_following_month_when_the_previous_has_no_scenes_either(monkeypatch, calls):
    monkeypatch.setenv("LANDCOVER_V3_CONFIG", str(CONFIG))
    no_scenes = {(TILE, 2025, 11), (TILE, 2025, 10)}

    def build(items):
        calls["build"].append(list(items))
        for t, y, m in items:
            if (t, y, m) not in no_scenes:
                touch(composite_path(t, y, m))
                touch(composite_water_path(t, y, m))

    c = TestClient(create_app(runner=jobs.JobRunner(
        build=build, predict=lambda run, t, y, m, mode: write_map(run, y, m), threaded=False)))
    make_run("a", "seasonal")
    job = c.post("/api/jobs", json={"tile": TILE, "month": "2026-02", "mode": "seasonal", "run": "a"}).json()
    done = c.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done"
    assert [b[0][1:] for b in calls["build"][1:]] == [(2025, 10), (2025, 12)]
    assert any("using 2025-12" in line for line in done["log"])
