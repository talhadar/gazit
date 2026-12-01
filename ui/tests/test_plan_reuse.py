"""Plan preview and job submission account for months already in the class map store (#33). No network."""
import json
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("rasterio")

from landcover import classmap_store  # noqa: E402
from landcover.aoi import parse_aoi  # noqa: E402
from landcover.classify_month import CLASSMAP_VERSION  # noqa: E402
from landcover_ui import app as app_mod  # noqa: E402

from ui.tests.test_phase7 import RECT, api, body, creds_file, runs, wait_idle, write_run  # noqa: E402,F401

LATEST, LATEST_REFINE = "v2_new", "v2b_a"      # the newest model in the `runs` fixture and its child run


def seed(year, month, *, run=LATEST, refine=LATEST_REFINE, stats=True):
    """A finished month for the test polygon in the store, as an earlier job would have left it."""
    geom = parse_aoi(RECT).geometry
    entry = classmap_store.entry_ref(geom, run, refine, CLASSMAP_VERSION)
    stem = f"seed_{year}{month:02d}"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        (src / f"{stem}_class.tif").write_bytes(b"c")
        (src / f"{stem}_quality.tif").write_bytes(b"q")
        (src / f"{stem}.stats.json").write_text(json.dumps(
            {"pct_clean": 100.0, "pct_fallback": 0.0, "pct_nodata": 0.0, "pixels_in_polygon": 5}))
        files = sorted(src.iterdir())
        classmap_store.publish(entry, geom, year, month, files)
        if not stats:       # an interrupted publish: rasters there, the stats file (written last) is not
            (entry.local_path() / f"{year}{month:02d}.stats.json").unlink()


def plan(api, **kw):
    r = api.post("/api/plan", json=body(**kw))
    assert r.status_code == 200, r.text
    return r.json()


def test_plan_without_store_entries_reuses_nothing(api):
    p = plan(api)
    assert p["summary"]["reused_months"] == 0 and p["summary"]["months"] == 2
    assert not any(m["reused"] for m in p["months"])
    assert p["summary"]["to_build"] > 0


def test_complete_entry_marks_the_month_and_lowers_to_build(api):
    before = plan(api)["summary"]
    tiles = len(plan(api)["tiles"]["selected"])
    seed(2020, 3)
    p = plan(api)
    assert [m["reused"] for m in p["months"]] == [True, False]
    assert p["summary"]["reused_months"] == 1 and p["summary"]["months"] == 2
    assert p["summary"]["to_build"] == before["to_build"] - tiles
    assert {c["status"] for c in p["composites"] if c["month"] == 3} == {"reused"}
    assert "1 of 2 months reused" in p["summary_text"]


def test_entry_for_a_different_model_does_not_count(api):
    seed(2020, 3, run="v2_old", refine=None)
    seed(2020, 4, run=LATEST, refine=None)         # same stage-1 model but no refinement: another key
    assert plan(api)["summary"]["reused_months"] == 0


def test_incomplete_entry_does_not_count(api):
    seed(2020, 3, stats=False)
    assert plan(api)["summary"]["reused_months"] == 0


def test_a_different_polygon_does_not_count(api):
    other = {**RECT, "geometry": {"type": "Polygon", "coordinates": [[
        [35.20, 32.55], [35.31, 32.55], [35.31, 32.65], [35.20, 32.65], [35.20, 32.55]]]}}
    geom = parse_aoi(other).geometry
    entry = classmap_store.entry_ref(geom, LATEST, LATEST_REFINE, CLASSMAP_VERSION)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "x_202003.stats.json").write_text("{}")
        classmap_store.publish(entry, geom, 2020, 3, [Path(tmp) / "x_202003.stats.json"])
    assert plan(api)["summary"]["reused_months"] == 0


def test_confirmation_counts_only_what_will_be_downloaded(api, monkeypatch):
    total = plan(api)["summary"]["to_build"]
    monkeypatch.setattr(app_mod, "CONFIRM_ABOVE", total - 1)
    assert plan(api)["needs_confirmation"] is True
    assert api.post("/api/jobs", json=body(profile="work")).status_code == 409
    seed(2020, 3)
    p = plan(api)
    assert p["needs_confirmation"] is False
    r = api.post("/api/jobs", json=body(profile="work"))
    assert r.status_code == 200, r.text
    wait_idle(api)


def test_all_months_reused_needs_no_valid_credentials(api):
    seed(2020, 3)
    seed(2020, 4)
    api.cred_state.update(ok=False, message="storage request failed: 403")
    r = api.post("/api/jobs", json=body(profile="work"))
    assert r.status_code == 200, r.text
    wait_idle(api)
    assert not [a for a in api.steps.calls if a[3] == "composite"]


def test_bad_credentials_still_fail_when_anything_is_to_be_built(api):
    seed(2020, 3)                        # April is not in the store
    api.cred_state.update(ok=False, message="storage request failed: 403")
    r = api.post("/api/jobs", json=body(profile="work"))
    assert r.status_code == 422 and "credentials" in r.text
    assert api.get("/api/jobs").json()["jobs"] == []


def test_latest_model_without_refinement_reuses_unrefined_entries_only(api):
    write_run("v2_newest", "single_image", "2026-06-01T00:00:00+00:00")       # newest, no child run
    seed(2020, 3, run="v2_newest", refine=None)
    seed(2020, 4, run="v2_newest", refine=LATEST_REFINE)                      # refined key: not this model's
    p = plan(api)
    assert [m["reused"] for m in p["months"]] == [True, False]


def test_plan_without_any_model_reuses_nothing(api, monkeypatch):
    seed(2020, 3)
    monkeypatch.setattr(app_mod, "latest_model", lambda: None)
    p = plan(api)
    assert p["summary"]["reused_months"] == 0 and not any(m["reused"] for m in p["months"])
