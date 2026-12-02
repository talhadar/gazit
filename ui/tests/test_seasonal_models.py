"""The model selector and the plan / job endpoints for seasonal models (#44). Fake steps, no network."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from landcover import classmap_store  # noqa: E402
from landcover.aoi import parse_aoi  # noqa: E402
from landcover.classify_month import CLASSMAP_VERSION  # noqa: E402
from landcover.paths import local_dir  # noqa: E402
from landcover_ui.models import latest_model, list_models  # noqa: E402
from tests.conftest import make_run  # noqa: E402

from ui.tests.test_phase7 import RECT, api, body, creds_file, runs, wait_idle, write_run  # noqa: E402,F401
from ui.tests.test_plan_reuse import seed  # noqa: E402

ACCEPT = {"acceptance": {"pass": True, "agri_precision": {"delta": 0.06, "pass": True}}}
REJECT = {"acceptance": {"pass": False, "agri_precision": {"delta": 0.0375, "pass": False}}}


def write_seasonal(name, created, comparison=ACCEPT, offsets=(3, 6, 9)):
    files = {"cv_metrics.json": json.dumps({"mean_accuracy": 0.9, "mean_macro_f1": 0.89})}
    if comparison is not None:
        files["comparison.json"] = json.dumps(comparison)
    make_run(name, {"kind": "seasonal", "created": created, "classes": {"0": "water", "1": "agricultural"},
                    "year": 2021, "lag_offsets": list(offsets)}, files)


def test_an_accepted_seasonal_run_is_offered_and_newest_wins(runs):
    write_seasonal("v2_seasonal", "2026-06-01T00:00:00+00:00")
    models = list_models()
    assert [m["id"] for m in models] == ["v2_seasonal", "v2_new", "v2_old"]
    s = models[0]
    assert s["kind"] == "seasonal" and s["lag_offsets"] == [3, 6, 9]
    assert all(m["kind"] == "single_image" and m["lag_offsets"] is None for m in models[1:])
    assert latest_model()["id"] == "v2_seasonal"


def test_a_seasonal_run_that_failed_or_never_ran_acceptance_is_not_offered(runs):
    write_seasonal("v2_rejected", "2026-06-01T00:00:00+00:00", REJECT)
    write_seasonal("v2_unchecked", "2026-06-02T00:00:00+00:00", None)
    assert [m["id"] for m in list_models()] == ["v2_new", "v2_old"]
    assert latest_model()["id"] == "v2_new"


def test_stage2_trained_on_the_seasonal_run_is_its_refinement(runs):
    write_seasonal("v2_seasonal", "2026-06-01T00:00:00+00:00")
    write_run("v2b_seasonal", "builtup_stage2", "2026-06-02T00:00:00+00:00", parent="v2_seasonal", macro_f1=0.8)
    top = latest_model()
    assert top["id"] == "v2_seasonal" and top["refinement"]["id"] == "v2b_seasonal"


@pytest.fixture
def seasonal(runs):
    write_seasonal("v2_seasonal", "2026-06-01T00:00:00+00:00")


def plan(api, **kw):
    r = api.post("/api/plan", json=body(**kw))
    assert r.status_code == 200, r.text
    return r.json()


def test_plan_with_a_seasonal_model_lists_lag_composites(api, seasonal):
    p = plan(api)                                   # 2020-03 and 2020-04
    tiles = len(p["tiles"]["selected"])
    assert [m["month"] for m in p["months"]] == [3, 4]
    assert p["lag_offsets"] == [3, 6, 9]
    assert {(m["year"], m["month"]) for m in p["lag_months"]} == {
        (2019, 12), (2019, 9), (2019, 6), (2020, 1), (2019, 10), (2019, 7)}
    assert p["summary"]["lag_composites"] == 6 * tiles
    assert p["summary"]["to_build"] == p["summary"]["composites"] and "lag" in p["summary_text"]


def test_plan_with_a_single_image_model_is_unchanged(api):
    p = plan(api)
    assert "lag_months" not in p and "lag_composites" not in p["summary"]
    assert all("roles" not in c for c in p["composites"])


def test_a_month_in_the_store_makes_its_private_lags_reused_but_not_shared_ones(api, seasonal):
    seed(2020, 3, run="v2_seasonal", refine=None)
    p = plan(api)
    assert [m["reused"] for m in p["months"]] == [True, False]
    st = {(c["year"], c["month"]): c["status"] for c in p["composites"] if c["tile"] == p["tiles"]["selected"][0]["tile"]}
    assert st[(2020, 3)] == "reused"                                  # March itself: reused, not needed by April
    assert st[(2019, 12)] == "reused"                                 # March's M-3, April does not use it
    assert st[(2019, 9)] == "reused"                                  # M-6 of March (April uses 2019-10 and 2019-07)
    assert st[(2020, 4)] == "to_download" and st[(2019, 10)] == "to_download"


def test_a_job_pins_the_seasonal_model_and_passes_lag_months_to_mosaic(api, seasonal):
    r = api.post("/api/jobs", json=body(profile="work", end="2020-04", start="2020-04"))
    assert r.status_code == 200, r.text
    wait_idle(api)
    job = api.svc.store.load(r.json()["id"])
    assert job["model"]["id"] == "v2_seasonal" and job["model"]["lag_offsets"] == [3, 6, 9]
    mosaic = next(" ".join(map(str, c)) for c in api.steps.calls if c[3] == "mosaic")
    assert "--model-run v2_seasonal" in mosaic and "--lag-months 202001 201910 201907" in mosaic
    assert job["months"][0]["lags"][0] == {"offset": 3, "month": "202001", "fallback": False}


def test_seasonal_and_single_image_maps_of_the_same_month_do_not_count_for_each_other(api, runs):
    seed(2020, 3, run="v2_new", refine=None)                          # a single-image map of March 2020 exists
    write_seasonal("v2_seasonal", "2026-06-01T00:00:00+00:00")
    assert plan(api)["summary"]["reused_months"] == 0                 # the seasonal model has none of its own
    seed(2020, 3, run="v2_seasonal", refine=None)
    assert plan(api)["summary"]["reused_months"] == 1


def test_a_single_image_model_stays_selectable_next_to_a_seasonal_one(api, seasonal):
    p = plan(api, model="v2_new")
    assert "lag_months" not in p
    assert plan(api, model="v2_seasonal")["lag_offsets"] == [3, 6, 9]
    r = api.post("/api/jobs", json=body(profile="work", model="v2_new"))
    assert r.status_code == 200, r.text
    wait_idle(api)
    job = api.svc.store.load(r.json()["id"])
    assert job["model"]["id"] == "v2_new" and "lag_offsets" not in job["model"]
    mosaic = next(" ".join(map(str, c)) for c in api.steps.calls if c[3] == "mosaic")
    assert "--lag-months" not in mosaic


def test_a_seasonal_model_gets_the_same_legend_and_colours_as_a_single_image_one(tmp_path):
    import numpy as np
    from landcover.predict import COLORMAP, _write_cog
    from landcover_ui import render

    cm = tmp_path / "x_class.tif"
    profile = dict(driver="GTiff", dtype="uint8", height=4, width=4, count=1, nodata=255)
    _write_cog(cm, np.array([[0, 1, 2, 3]] * 4, dtype="uint8"), profile, COLORMAP)
    classes = {"0": "water", "1": "agricultural", "2": "human_made", "3": "other"}
    single = render.legend({"classes": classes}, cm)
    seasonal = render.legend({"classes": classes, "kind": "seasonal", "lag_offsets": [3, 6, 9]}, cm)
    assert seasonal == single and seasonal
    assert all(r["color"] == list(COLORMAP[r["code"]][:3]) for r in seasonal)
