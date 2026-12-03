import json

import pytest
import requests
import responses

from landcover_v3.osm import OsmError, fetch_buildings, filter_key, split_box
from landcover_v3.paths import osm_buildings_path

from conftest import BBOX, URL, collection, feat, make_cfg


def no_sleep(_):
    pass


@responses.activate
def test_fetch_sends_snapshot_filter_and_bbox_and_caches():
    responses.post(URL, json=collection(feat("way/1"), feat("way/2")))
    cfg = make_cfg()
    got = fetch_buildings(cfg, "36RUV", BBOX, sleep=no_sleep)
    assert [f["properties"]["@osmId"] for f in got] == ["way/1", "way/2"]
    body = responses.calls[0].request.body
    assert "time=2021-07-01" in body and "bboxes=34.000000%2C31.000000%2C35.000000%2C32.000000" in body
    assert "clipGeometry=false" in body
    assert "building%3D%2A" in body and "not+building+in" in body and "no%2C+ruins%2C+construction" in body
    # second run: served from the cache, no API call
    again = fetch_buildings(cfg, "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 1 and len(again) == 2


@responses.activate
def test_cache_is_per_snapshot_and_filter():
    responses.post(URL, json=collection(feat("way/1")))
    fetch_buildings(make_cfg(), "36RUV", BBOX, sleep=no_sleep)
    fetch_buildings(make_cfg(snapshot="2020-07-01"), "36RUV", BBOX, sleep=no_sleep)
    fetch_buildings(make_cfg(building={"exclude_values": ["no"]}), "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 3


@responses.activate
def test_split_up_front_stitches_without_duplicates():
    # every box returns the same big building (crossing the edges) plus one of its own
    n = {"i": 0}

    def cb(request):
        n["i"] += 1
        return 200, {}, json.dumps(collection(feat("way/shared"), feat(f"way/{n['i']}", 34.0 + 0.1 * n["i"])))
    responses.add_callback(responses.POST, URL, callback=cb)
    got = fetch_buildings(make_cfg(split=2), "36RUV", BBOX, sleep=no_sleep)
    ids = sorted(f["properties"]["@osmId"] for f in got)
    assert len(responses.calls) == 4
    assert ids == ["way/1", "way/2", "way/3", "way/4", "way/shared"]


@responses.activate
def test_too_many_features_quarters_the_box():
    def cb(request):
        box = [float(v) for v in dict(p.split("=") for p in request.body.split("&"))["bboxes"].replace("%2C", ",").split(",")]
        big = box[2] - box[0] > 0.9
        feats = [feat(f"way/{i}") for i in range(3 if big else 1)]
        return 200, {}, json.dumps(collection(*feats))
    responses.add_callback(responses.POST, URL, callback=cb)
    got = fetch_buildings(make_cfg(max_features_per_box=2), "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 5  # whole box, then four quarters
    assert len(got) == 1  # the quarters all return way/0


@responses.activate
def test_timeout_quarters_then_gives_up_at_max_depth():
    responses.post(URL, body=requests.Timeout())
    with pytest.raises(OsmError, match="too big"):
        fetch_buildings(make_cfg(max_depth=1), "36RUV", BBOX, sleep=no_sleep)
    assert not osm_buildings_path("2021-07-01", "36RUV", filter_key(make_cfg())).exists()


@responses.activate
def test_unreachable_api_raises_and_writes_no_cache():
    responses.post(URL, body=requests.ConnectionError("down"))
    cfg = make_cfg()
    with pytest.raises(OsmError, match="unreachable"):
        fetch_buildings(cfg, "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 2  # retries
    assert not osm_buildings_path(cfg.osm.snapshot, "36RUV", filter_key(cfg)).exists()


@responses.activate
def test_truncated_answer_raises():
    responses.post(URL, body='{"type":"FeatureCollection","features":[{"type"')
    with pytest.raises(OsmError, match="truncated"):
        fetch_buildings(make_cfg(), "36RUV", BBOX, sleep=no_sleep)


@responses.activate
def test_error_answer_raises_immediately():
    responses.post(URL, status=400, json={"status": 400, "message": "bad filter"})
    with pytest.raises(OsmError, match="HTTP 400"):
        fetch_buildings(make_cfg(), "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 1


@responses.activate
def test_server_error_is_retried_then_succeeds():
    responses.post(URL, status=503)
    responses.post(URL, json=collection(feat("way/1")))
    assert len(fetch_buildings(make_cfg(), "36RUV", BBOX, sleep=no_sleep)) == 1


def test_split_box_covers_the_box():
    boxes = split_box((0, 0, 4, 2), 2)
    assert len(boxes) == 4 and (0, 0, 2, 1) in boxes and (2, 1, 4, 2) in boxes


@responses.activate
def test_connect_timeout_is_unreachable_not_too_big():
    responses.post(URL, body=requests.ConnectTimeout())
    with pytest.raises(OsmError, match="unreachable"):
        fetch_buildings(make_cfg(), "36RUV", BBOX, sleep=no_sleep)
    assert len(responses.calls) == 2  # retries only, no quartering
