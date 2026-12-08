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
