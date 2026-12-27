"""Rolling yearly models in plans and jobs, without external imagery."""
from landcover.predict import window_months

from ui.tests.test_phase7 import api, body, creds_file, runs, wait_idle, write_run  # noqa: F401
from ui.tests.test_plan_reuse import seed
from ui.tests.test_seasonal_jobs import TILES, cached_all, env  # noqa: F401
from ui.tests.test_jobs import AOI, make_plan


def yearly_job(store, months=((2022, 1),), keep=False):
    return store.create(
        AOI, make_plan(months=months, tiles=TILES), name="field", config="cfg.yaml",
        model={"run": "yearly1", "kind": "yearly", "config": "v1.yaml"},
        options={"keep_composites": keep},
    )


def test_yearly_plan_and_job_pin_rolling_window(api):
    write_run("yearly1", "yearly", "2026-06-01T00:00:00+00:00")
    request = body(start="2022-01", end="2022-01", model="yearly1", profile="work", confirmed=True)
    response = api.post("/api/plan", json=request)
    assert response.status_code == 200, response.text
    plan = response.json()
    assert plan["model_kind"] == "yearly"
    assert {(c["year"], c["month"]) for c in plan["composites"]} == set(window_months(2022, 1))
    assert plan["summary"]["composites"] == 12 * len(plan["tiles"]["selected"])

    response = api.post("/api/jobs", json=request)
    assert response.status_code == 200, response.text
    wait_idle(api)
    job = api.svc.store.load(response.json()["id"])
    assert job["model"]["kind"] == "yearly"
    assert job["model"]["config"].endswith("v1.yaml")
    assert job["status"] == "done"
    commands = [c[3:] for c in api.steps.calls]
    assert len([c for c in commands if c[0] == "composite"]) == plan["summary"]["composites"]
    mosaic = next(c for c in commands if c[0] == "mosaic")
    assert mosaic[mosaic.index("--model-kind") + 1] == "yearly"
    assert "--lag-months" not in mosaic


def test_yearly_plan_keeps_shared_composites_when_a_result_is_reused(api):
    write_run("yearly1", "yearly", "2026-06-01T00:00:00+00:00")
    seed(2022, 1, run="yearly1", refine=None)
    response = api.post("/api/plan", json=body(start="2022-01", end="2022-02", model="yearly1"))
    assert response.status_code == 200, response.text
    plan = response.json()
    assert [m["reused"] for m in plan["months"]] == [True, False]
    tile = plan["tiles"]["selected"][0]["tile"]
    status = {(c["year"], c["month"]): c["status"] for c in plan["composites"] if c["tile"] == tile}
    assert status[(2021, 2)] == "reused"
    assert status[(2022, 1)] == "to_download"


def test_yearly_reuses_and_protects_shared_inputs_until_last_result(env):
    store, build = env
    fake, runner = build(cached=cached_all((2021, 2)))
    job = runner.run_job(yearly_job(store, months=((2022, 1), (2022, 2)))["id"])
    assert job["status"] == "done"
    built = fake.composites_built()
    assert len(built) == len(set(built))
    assert (2021, 2) not in built
    order = [c for c in fake.calls if c[0] in ("mosaic", "delete")]
    second = order.index(("mosaic", 2022, 2))
    assert order.index(("delete", 2022, 1)) > second
    assert ("delete", 2021, 2) not in order


def test_yearly_job_shares_a_mosaic_cache_that_never_outlives_the_run(env):
    store, build = env
    fake, runner = build(cached=cached_all((2021, 2)))
    job = yearly_job(store, months=((2022, 1), (2022, 2)))
    cache = store.log_path(job["id"]).parent / ".mosaics"
    cache.mkdir()
    (cache / "stale.tif").write_bytes(b"x")
    assert runner.run_job(job["id"])["status"] == "done"
    assert [a[a.index("--mosaic-cache") + 1] for a in fake.mosaic_args] == [str(cache)] * 2
    assert not cache.exists()


def test_yearly_missing_window_input_fails_without_fallback(env):
    store, build = env
    fake, runner = build(no_scenes={(TILES[0], 2021, 4)})
    job = runner.run_job(yearly_job(store)["id"])
    assert job["months"][0]["status"] == "failed"
    assert "2021-04" in job["months"][0]["reason"]
    assert not fake.mosaic_args
    assert not fake.deleted


def test_yearly_cleanup_preserves_preexisting_tile_in_partly_cached_month(env):
    store, build = env
    fake, runner = build(cached={(TILES[0], 2021, 4)})
    job = runner.run_job(yearly_job(store)["id"])
    assert job["status"] == "done"
    assert (TILES[0], 2021, 4) not in fake.deleted
    assert (TILES[1], 2021, 4) in fake.deleted


def test_yearly_partial_anchor_fails_instead_of_publishing_partial_map(env):
    store, build = env
    fake, runner = build(no_scenes={(TILES[1], 2022, 1)})
    job = runner.run_job(yearly_job(store)["id"])
    assert job["months"][0]["status"] == "failed"
    assert TILES[1] in job["months"][0]["reason"]
    assert not fake.mosaic_args


def test_yearly_missing_anchor_on_all_tiles_fails(env):
    store, build = env
    fake, runner = build(no_scenes={(tile, 2022, 1) for tile in TILES})
    job = runner.run_job(yearly_job(store)["id"])
    assert job["months"][0]["status"] == "failed"
    assert "2022-01" in job["months"][0]["reason"]
    assert not fake.mosaic_args


def test_urban_greenery_is_a_yearly_option_with_its_own_store_variant(api):
    write_run("yearly1", "yearly", "2026-06-01T00:00:00+00:00")
    seed(2022, 1, run="yearly1", refine=None)      # a plain stored result is not the cleaned one
    request = body(start="2022-01", end="2022-01", model="yearly1", profile="work", confirmed=True,
                   urban_greenery=True)
    assert [m["reused"] for m in api.post("/api/plan", json=request).json()["months"]] == [False]
    assert api.post("/api/plan", json=dict(request, urban_greenery=False)).json()["months"][0]["reused"]

    response = api.post("/api/jobs", json=request)
    assert response.status_code == 200, response.text
    wait_idle(api)
    job = api.svc.store.load(response.json()["id"])
    assert job["options"]["urban_greenery"] is True and job["status"] == "done"
    mosaic = next(c[3:] for c in api.steps.calls if c[3] == "mosaic")
    assert "--urban-greenery" in mosaic
    assert job["months"][0]["outputs"]["urban_class_map"] == "field_202201_urban_class.tif"

    single = api.post("/api/jobs", json=body(model="v2_new", profile="work", confirmed=True, urban_greenery=True))
    assert single.status_code == 422 and "yearly model" in single.text
