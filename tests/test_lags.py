import json
from datetime import date

from landcover.aoi import build_plan, parse_aoi
from landcover.lags import lag_candidates, lag_month, lag_months
from tests.test_aoi import grid, poly

OFFS = [3, 6, 9]


def test_lag_months_are_real_calendar_months_across_years():
    assert lag_month(2022, 1, 3) == (2021, 10)
    assert lag_months(2022, 1, OFFS) == [(2021, 10), (2021, 7), (2021, 4)]
    assert lag_months(2022, 7, OFFS) == [(2022, 4), (2022, 1), (2021, 10)]
    assert lag_month(2022, 12, 12) == (2021, 12)


def test_lag_fallback_order_is_k_then_one_earlier_then_one_later():
    assert lag_candidates(2022, 1, 3) == [(2021, 10), (2021, 9), (2021, 11)]
    assert lag_candidates(2022, 4, 3) == [(2022, 1), (2021, 12), (2022, 2)]


def _plan(cached=(), end="2022-04", start="2022-01", offsets=OFFS, every=1):
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 36.5, 31.8)})
    return build_plan(aoi, end, every, start=start, today=date(2023, 1, 1), grid=grid(),
                      is_cached=lambda t, y, m: (y, m) in cached, lag_offsets=offsets)


def test_seasonal_plan_lists_anchor_and_lag_composites_once():
    plan = _plan()
    by = {(c["year"], c["month"]): c for c in plan["composites"] if c["tile"] == plan["tiles"]["selected"][0]["tile"]}
    anchors = {(2022, m) for m in (1, 2, 3, 4)}
    # Jan..Apr 2022 lags: Oct/Jul/Apr 2021, Nov/Aug/May, Dec/Sep/Jun, Jan 2022/Oct/Jul 2021 (Oct and Jul shared, Jan an anchor)
    lag_only = {(2021, m) for m in (4, 5, 6, 7, 8, 9, 10, 11, 12)}
    assert set(by) == anchors | lag_only                      # deduplicated: one entry per tile and month
    assert by[(2022, 1)]["roles"] == ["anchor", "lag"]        # Jan is an anchor and Apr's M-3 lag
    assert by[(2022, 2)]["roles"] == ["anchor"] and by[(2021, 10)]["roles"] == ["lag"]
    assert by[(2021, 10)]["needed_by"] == [[2022, 1], [2022, 4]]
    assert plan["lag_months"] == [{"year": y, "month": m} for y, m in sorted(lag_only)]
    assert len(plan["composites"]) == 2 * len(by)            # two tiles in the synthetic grid
    json.dumps(plan)


def test_seasonal_plan_preview_separates_fetch_from_cached():
    plan = _plan(cached={(2021, 10), (2022, 1)})
    s = plan["summary"]
    assert s["composites"] == 13 * 2 and s["cached"] == 2 * 2 and s["to_build"] == 11 * 2
    assert s["lag_composites"] == 10 * 2 and s["lag_cached"] == 2 * 2 and s["lag_to_build"] == 8 * 2
    assert "lag" in plan["summary_text"] and "to build" in plan["summary_text"]
    st = {(c["year"], c["month"]): c["status"] for c in plan["composites"]}
    assert st[(2021, 10)] == "cached" and st[(2021, 11)] == "to_download"


def test_future_months_need_no_lags_and_single_image_plans_are_unchanged():
    aoi = parse_aoi({"type": "Feature", "geometry": poly(35.2, 31.2, 36.5, 31.8)})
    p = build_plan(aoi, "2023-03", 1, start="2023-01", today=date(2023, 2, 10), grid=grid(),
                   is_cached=lambda *a: False, lag_offsets=OFFS)
    needed = {(c["year"], c["month"]) for c in p["composites"] if c["status"] != "future"}
    assert not needed & {(2022, 12), (2022, 9), (2022, 6), (2023, 3)}      # March 2023 is in the future: no lags for it
    assert {(2022, 10), (2022, 7), (2022, 4), (2022, 11), (2022, 8), (2022, 5)} <= needed
    plain = build_plan(aoi, "2023-03", 1, start="2023-01", today=date(2023, 2, 10), grid=grid(),
                       is_cached=lambda *a: False)
    assert "roles" not in plain["composites"][0] and "lag_months" not in plain
    assert plain["summary"] == {"composites": 4, "cached": 0, "to_build": 4, "future": 2}
