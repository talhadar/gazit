import copy
import json
from pathlib import Path

import pytest
import responses

from landcover.credentials import CredentialsError, load_credentials
from landcover.search import (STAC_URL, Scene, get_scene_table, normalize_item, search_scenes,
                              sort_scenes)

FIX = json.loads((Path(__file__).parent / "fixtures" / "stac_36RUV_2021_03.json").read_text())


def test_normalize_item():
    s = normalize_item(FIX["features"][0])
    assert s.tile == "36RUV"
    assert s.processing_baseline == "05.00"
    assert s.datetime.startswith("2021-03-29")
    assert s.relative_orbit == 21
    assert set(s.assets) == {"B02", "B03", "B04", "B08", "B11", "SCL"}
    assert all(h.startswith("s3://") for h in s.assets.values())


def test_normalize_missing_asset_raises():
    item = copy.deepcopy(FIX["features"][0])
    del item["assets"]["SCL_20m"]
    with pytest.raises(ValueError, match="SCL_20m"):
        normalize_item(item)


@responses.activate
def test_search_orders_by_time_and_keeps_same_date():
    a = copy.deepcopy(FIX["features"][0])  # 2021-03-29T08:25
    b = copy.deepcopy(FIX["features"][0])
    b["id"], b["properties"]["datetime"] = "other_same_day", "2021-03-29T10:00:00Z"
    page = {"features": [b, a, *FIX["features"][1:]], "links": []}
    responses.post(f"{STAC_URL}/search", json=page)
    scenes = search_scenes("36RUV", 2021)
    times = [s.datetime for s in scenes]
    assert times == sorted(times)
    same = [s for s in scenes if s.datetime.startswith("2021-03-29")]
    assert [s.product_id for s in same] == [a["id"], "other_same_day"]
    body = json.loads(responses.calls[0].request.body)
    assert body["filter"]["args"][1] == "MGRS-36RUV" and body["datetime"].startswith("2021-01-01")


@responses.activate
def test_pagination_follows_next_link():
    responses.post(f"{STAC_URL}/search", json={
        "features": FIX["features"][:2],
        "links": [{"rel": "next", "method": "GET", "href": f"{STAC_URL}/search?token=2"}]})
    responses.get(f"{STAC_URL}/search?token=2", json={"features": FIX["features"][2:], "links": []})
    assert len(search_scenes("36RUV", 2021)) == 4


def test_scene_table_cached_not_requeried(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    calls = []

    def fake(tile, year):
        calls.append(tile)
        return sort_scenes([normalize_item(i) for i in FIX["features"]])

    first = get_scene_table("36RUV", 2021, searcher=fake)
    second = get_scene_table("36RUV", 2021, searcher=fake)
    assert calls == ["36RUV"] and first == second and isinstance(second[0], Scene)
    get_scene_table("36RUV", 2021, force=True, searcher=fake)
    assert len(calls) == 2


def test_credentials_from_env():
    c = load_credentials(env={"CDSE_S3_ACCESS_KEY": "a", "CDSE_S3_SECRET_KEY": "b"})
    assert (c.access_key, c.secret_key) == ("a", "b")
    assert "b" not in repr(c)


def test_credentials_from_profile(tmp_path):
    f = tmp_path / "creds"
    f.write_text("[cdse]\naws_access_key_id = AK\naws_secret_access_key = SK\n")
    c = load_credentials("cdse", env={"CDSE_CREDENTIALS_FILE": str(f)})
    assert (c.access_key, c.secret_key) == ("AK", "SK")
    with pytest.raises(CredentialsError):
        load_credentials("nope", env={"CDSE_CREDENTIALS_FILE": str(f)})


def test_credentials_missing():
    with pytest.raises(CredentialsError):
        load_credentials(env={})
