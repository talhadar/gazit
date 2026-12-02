"""Seasonal jobs (#44): lag composites are planned, reused, protected from cleanup and fall back. Fake steps, no network."""
import json
from pathlib import Path

import pytest

from landcover_ui.jobs import JobRunner, JobStore
from ui.tests.test_jobs import AOI, Fake, make_plan

TILES = ("36RUV", "36RVV")
OFFS = [3, 6, 9]


class SeasonalFake(Fake):
    """Also records composite deletions in call order, so tests can say what was still needed when."""

    def delete(self, tiles, year, month):
        self.calls.append(("delete", year, month))
        self.cached -= {(t, year, month) for t in tiles}                    # really gone: needing it again means a rebuild
        return super().delete(tiles, year, month)

    def lag_args(self):
        out = []
        for a in self.mosaic_args:
            out.append(a[a.index("--lag-months") + 1:a.index("--lag-months") + 4] if "--lag-months" in a else None)
        return out

    def composites_built(self):
        return [(c[2], c[3]) for c in self.calls if c[0] == "composite" and c[1] == TILES[0]]


@pytest.fixture
def env(tmp_path):
    store = JobStore(tmp_path / "jobs")

    def build(**kw):
        fake = SeasonalFake(store.local_root, **kw)
        fake.deleted = []
        return fake, JobRunner(store, executor=fake, composite_exists=fake.exists, composite_delete=fake.delete)
    return store, build


def seasonal_job(store, months=((2022, 1),), keep=False, **kw):
    return store.create(AOI, make_plan(months=months, tiles=TILES), name="field", config="cfg.yaml",
                        model={"run": "seasonal1", "config": "seasonal.yaml", "lag_offsets": OFFS},
                        options={"keep_composites": keep}, **kw)


def cached_all(*ym):
    return {(t, y, m) for t in TILES for y, m in ym}


def test_lags_are_fetched_when_missing_and_reused_when_cached(env):
    store, build = env
    fake, runner = build(cached=cached_all((2021, 10), (2022, 1)))
    job = runner.run_job(seasonal_job(store)["id"])
    assert job["status"] == "done"
    assert fake.composites_built() == [(2021, 7), (2021, 4)]                # Oct 2021 and the anchor were cached
    assert fake.lag_args() == [["202110", "202107", "202104"]]
    assert job["months"][0]["lags"] == [{"offset": k, "month": ym, "fallback": False}
                                        for k, ym in zip(OFFS, ("202110", "202107", "202104"))]


def test_composites_shared_between_months_are_fetched_once(env):
    store, build = env
    fake, runner = build()
    runner.run_job(seasonal_job(store, months=((2022, 1), (2022, 4)))["id"])
    built = fake.composites_built()
    assert len(built) == len(set(built))                                    # nothing fetched twice
    assert set(built) == {(2022, 1), (2022, 4), (2021, 10), (2021, 7), (2021, 4)}
    # Apr 2022's M-3 lag is Jan 2022, which is also an anchor of this job
    assert fake.lag_args()[1] == ["202201", "202110", "202107"]


def test_cleanup_keeps_a_composite_until_the_last_month_that_needs_it(env):
    store, build = env
    fake, runner = build()
    runner.run_job(seasonal_job(store, months=((2022, 1), (2022, 4)))["id"])
    order = [c for c in fake.calls if c[0] in ("mosaic", "delete")]
    jan_mosaic, apr_mosaic = order.index(("mosaic", 2022, 1)), order.index(("mosaic", 2022, 4))
    deleted_at = {}
    for i, c in enumerate(order):
        if c[0] == "delete":
            assert (c[1], c[2]) not in deleted_at                           # each month is freed once
            deleted_at[(c[1], c[2])] = i
    assert deleted_at[(2022, 1)] > apr_mosaic                               # Jan is Apr's M-3 lag
    assert deleted_at[(2021, 10)] > apr_mosaic and deleted_at[(2021, 7)] > apr_mosaic   # shared lags
    assert deleted_at[(2021, 4)] > jan_mosaic                               # Jan's own M-9, no one else needs it
    assert set(deleted_at) == {(2022, 1), (2022, 4), (2021, 10), (2021, 7), (2021, 4)}


def test_cleanup_spares_lag_composites_the_job_neither_built_nor_planned(env):
    store, build = env
    fake, runner = build(cached=cached_all((2021, 10), (2021, 7), (2021, 4)))
    runner.run_job(seasonal_job(store)["id"])
    assert {(y, m) for _, y, m in fake.deleted} == {(2022, 1)}              # pre-existing lags are not the job's to delete


def test_keep_composites_deletes_nothing(env):
    store, build = env
    fake, runner = build()
    runner.run_job(seasonal_job(store, months=((2022, 1), (2022, 4)), keep=True)["id"])
    assert fake.deleted == []


def test_lag_falls_back_to_the_month_before_then_the_month_after(env):
    store, build = env
    none_for = lambda ym: {(t, *ym) for t in TILES}   # noqa: E731
    fake, runner = build(no_scenes=none_for((2021, 10)))
    job = runner.run_job(seasonal_job(store)["id"])
    assert fake.lag_args() == [["202109", "202107", "202104"]]              # M-3-1 first
    assert job["months"][0]["lags"][0] == {"offset": 3, "month": "202109", "fallback": True}
    assert [m for m in fake.composites_built() if m in {(2021, 10), (2021, 9), (2021, 11)}] == [(2021, 10), (2021, 9)]

    store2, build2 = env
    fake2, runner2 = build2(no_scenes=none_for((2021, 10)) | none_for((2021, 9)))
    job2 = runner2.run_job(seasonal_job(store2)["id"])
    assert fake2.lag_args()[0][0] == "202111"                               # then M-3+1
    assert job2["months"][0]["lags"][0]["fallback"] is True and job2["status"] == "done"


def test_a_lag_with_no_usable_candidate_fails_the_month_with_a_clear_reason(env):
    store, build = env
    dead = {(t, 2021, m) for t in TILES for m in (9, 10, 11)}
    fake, runner = build(no_scenes=dead)
    job = runner.run_job(seasonal_job(store, months=((2022, 1), (2022, 2)))["id"])
    jan, feb = job["months"]
    assert jan["status"] == "failed"
    assert "M-3" in jan["reason"] and "2021-10, 2021-09 or 2021-11" in jan["reason"] and "no scenes" in jan["reason"]
    assert ("mosaic", 2022, 1) not in fake.calls                             # never classified from a broken lag set
    assert feb["status"] == "done" and feb["lags"][0] == {"offset": 3, "month": "202112", "fallback": True}
    assert job["status"] == "failed"


def test_an_anchor_without_scenes_is_skipped_before_any_lag_is_fetched(env):
    store, build = env
    fake, runner = build(no_scenes={(t, 2022, 1) for t in TILES})
    job = runner.run_job(seasonal_job(store)["id"])
    assert job["months"][0]["status"] == "skipped"
    assert fake.composites_built() == [(2022, 1)]


def test_a_failing_lag_download_fails_the_month_with_the_exit_code(env):
    store, build = env
    fake, runner = build(fail_composite={(TILES[0], 2021, 10)})
    job = runner.run_job(seasonal_job(store)["id"])
    m = job["months"][0]
    assert m["status"] == "failed" and "2021-10" in m["reason"] and "exit code 1" in m["reason"]


def test_single_image_jobs_fetch_no_lags_and_pass_no_lag_months(env):
    store, build = env
    fake, runner = build()
    job = runner.run_job(store.create(AOI, make_plan(months=((2022, 1),), tiles=TILES), name="field", config="c.yaml",
                                      model={"run": "r1", "config": "v2.yaml"})["id"])
    assert fake.composites_built() == [(2022, 1)] and fake.lag_args() == [None]
    assert "lags" not in job["months"][0]
