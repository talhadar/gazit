"""Job planner: which composites each mode needs, what is built, lag fallback, class-map reuse."""
import pytest

from landcover_v3 import plan
from landcover_v3.paths import composite_path, composite_water_path, prediction_path
from tests.conftest import local

T = "36RUV"


def touch(ref):
    p = local(ref)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def have(y, m, sidecar=True):
    touch(composite_path(T, y, m))
    if sidecar:
        touch(composite_water_path(T, y, m))


def build_of(p):
    return [f"{y}-{m:02d}" for y, m in p["build"]]


def test_months_needed_per_mode():
    assert plan.months_needed("single", (2026, 2)) == [("anchor", (2026, 2))]
    assert [m for _, m in plan.months_needed("seasonal", (2026, 2))] == [(2026, 2), (2025, 11), (2025, 8), (2025, 5)]
    y = plan.months_needed("yearly", (2026, 2))
    assert [m for _, m in y][0] == (2025, 3) and y[-1][1] == (2026, 2) and len(y) == 12
    with pytest.raises(ValueError):
        plan.months_needed("weekly", (2026, 2))


def test_single_builds_only_a_missing_anchor():
    p = plan.plan_job(T, 2026, 2, "single", "r1")
    assert build_of(p) == ["2026-02"] and not p["reuse"]
    have(2026, 2)
    assert build_of(plan.plan_job(T, 2026, 2, "single", "r1")) == []


def test_missing_sidecar_is_rebuilt_to_backfill():
    have(2026, 2, sidecar=False)
    assert build_of(plan.plan_job(T, 2026, 2, "single", "r1")) == ["2026-02"]


def test_seasonal_builds_missing_lags_and_reuses_existing():
    have(2026, 2)
    have(2025, 11)
    p = plan.plan_job(T, 2026, 2, "seasonal", "r1")
    assert build_of(p) == ["2025-08", "2025-05"]
    assert [(c["role"], c["status"]) for c in p["composites"]] == [
        ("anchor", "present"), ("lag3", "present"), ("lag6", "build"), ("lag9", "build")]


def test_seasonal_uses_a_neighbour_instead_of_building_a_missing_lag():
    have(2026, 2)
    have(2025, 11)
    have(2025, 7)                       # M-6 = 2025-08 is missing; M-6-1 exists
    have(2025, 5)
    p = plan.plan_job(T, 2026, 2, "seasonal", "r1")
    lag6 = next(c for c in p["composites"] if c["role"] == "lag6")
    assert lag6["status"] == "present" and lag6["used"] == "2025-07" and lag6["wanted"] == "2025-08"
    assert build_of(p) == []


def test_seasonal_lag_with_nothing_nearby_is_built_with_fallbacks_listed():
    p = plan.plan_job(T, 2026, 2, "seasonal", "r1")
    lag3 = next(c for c in p["composites"] if c["role"] == "lag3")
    assert lag3["status"] == "build" and lag3["fallbacks"] == ["2025-10", "2025-12"]
    assert "2025-11" in build_of(p)


def test_yearly_needs_the_twelve_months_and_builds_the_missing():
    for y, m in [(2025, 3), (2025, 4), (2026, 1), (2026, 2)]:
        have(y, m)
    p = plan.plan_job(T, 2026, 2, "yearly", "r1")
    assert len(p["composites"]) == 12
    assert len(p["build"]) == 8 and (2025, 3) not in p["build"]


def test_existing_class_map_is_reused_and_nothing_is_built():
    ref = prediction_path("r1", T, 2026, 2)
    touch(ref)
    for mode in ("single", "seasonal", "yearly"):
        p = plan.plan_job(T, 2026, 2, mode, "r1")
        assert p["reuse"] and p["build"] == [] and p["map_key"] == ref.key
    other = plan.plan_job(T, 2026, 2, "single", "r2")     # a different run does not reuse it
    assert not other["reuse"] and build_of(other) == ["2026-02"]
