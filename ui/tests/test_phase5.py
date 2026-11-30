"""Phase 5: the pair rule, the per-class comparison and the compare route."""
import pytest

from landcover_ui import compare, pairing
from landcover_ui.pairing import pick_pair

from ui.tests.test_phase8 import job, write_class  # noqa: F401  (fixture reuse)


def ym(*pairs):
    return list(pairs)


# ---------------------------------------------------------------- pair rule
def test_no_months_or_one_month_gives_no_pair():
    for months in ([], [(2021, 3)], [None, (2021, 3)], [(2021, 3), (2021, 3)]):
        p = pick_pair(months)
        assert p["from"] is None and p["to"] is None and p["note"]


def test_span_of_twelve_months_or_less_is_first_vs_last():
    p = pick_pair([(2020, 1), (2020, 6), (2020, 12)])
    assert (p["from"], p["to"]) == (0, 2)
    assert "first vs last" in p["note"]
    two = pick_pair([(2021, 3), (2021, 4)])
    assert (two["from"], two["to"]) == (0, 1)


def test_exactly_twelve_months_is_still_first_vs_last():
    p = pick_pair([(2020, 1), (2020, 7), (2021, 1)])
    assert (p["from"], p["to"]) == (0, 2)


def test_longer_span_is_first_vs_first_plus_twelve():
    p = pick_pair([(2020, 1), (2020, 6), (2021, 1), (2021, 2)])      # span 13
    assert (p["from"], p["to"]) == (0, 2)
    assert "2020-01" in p["note"] and "2021-01" in p["note"]


def test_2020_01_to_2021_02_compares_2020_01_with_2021_01():
    months = [(2020, 1), (2020, 9), (2021, 1), (2021, 2)]
    p = pick_pair(months)
    assert months[p["from"]] == (2020, 1) and months[p["to"]] == (2021, 1)


def test_missing_target_uses_nearest_earlier_month_and_says_so():
    months = [(2020, 1), (2020, 5), (2020, 11), (2021, 3)]           # 2021-01 missing; 2020-11 is nearest earlier
    p = pick_pair(months)
    assert months[p["to"]] == (2020, 11) and p["from"] == 0
    assert "2021-01" in p["note"] and "2020-11" in p["note"] and "10 months" in p["note"]


def test_missing_target_with_nothing_between_uses_the_next_month_after():
    months = [(2020, 1), (2022, 1), (2022, 6)]
    p = pick_pair(months)
    assert months[p["from"]] == (2020, 1) and months[p["to"]] == (2022, 1)
    assert "2021-01" in p["note"] and "24 months" in p["note"]


def test_the_pair_never_compares_a_month_with_itself():
    for months in ([(2020, 1), (2021, 6)], [(2020, 1), (2020, 2), (2023, 5)], [(2019, 12), (2021, 1), (2021, 2)]):
        p = pick_pair(months)
        assert months[p["from"]] != months[p["to"]]


def test_duplicate_months_stay_distinct_by_position():
    months = [(2020, 1), (2020, 1), (2021, 1)]
    p = pick_pair(months)
    assert p["from"] == 0 and p["to"] == 2
    months = [(2020, 1), (2020, 6), (2020, 6)]
    assert pick_pair(months)["to"] in (1, 2)


def test_two_different_months_pair_first_vs_last_whatever_the_gap():
    far = pick_pair([(2023, 6), (2025, 6)])
    assert (far["from"], far["to"]) == (0, 1)
    assert far["note"] == "Two months loaded: 2023-06 to 2025-06 (24 months)."
    near = pick_pair([(2021, 3), (2021, 9)])
    assert (near["from"], near["to"]) == (0, 1)
    assert near["note"] == "Two months loaded: 2021-03 to 2021-09 (6 months)."
    assert "is not loaded" not in far["note"]


def test_two_different_months_with_duplicates_use_the_first_duplicate():
    p = pick_pair([(2023, 6), (2023, 6), (2025, 6)])
    assert (p["from"], p["to"]) == (0, 2)
    assert p["note"].startswith("Two months loaded")
    p = pick_pair([(2023, 6), (2025, 6), (2025, 6)])
    assert p["from"] == 0 and p["to"] in (1, 2)


def test_two_months_given_out_of_order_still_pair_chronologically():
    p = pick_pair([(2025, 6), (2023, 6)])
    assert (p["from"], p["to"]) == (1, 0)


def test_single_loaded_note_mentions_loading_more():
    assert "at least two" in pick_pair([(2021, 3)])["note"]


# ---------------------------------------------------------------- per-class table
LEG_A = [{"code": 0, "name": "water", "color": [1, 2, 3]}, {"code": 1, "name": "agri", "color": [4, 5, 6]}]


def test_table_has_classes_in_only_one_map_and_unknown_codes():
    a = {"counts": {0: 10, 1: 90}, "nodata": 5, "total": 100}
    b = {"counts": {1: 60, 2: 20, 9: 20}, "nodata": 0, "total": 100}
    rows = {r["code"]: r for r in compare.class_table(a, b, LEG_A, LEG_A)}
    assert sorted(rows) == [0, 1, 2, 9]
    assert rows[0]["to"]["pixels"] == 0 and rows[0]["d_pixels"] == -10
    assert rows[2]["from"]["pixels"] == 0 and rows[2]["name"] == "class 2" and rows[2]["unknown"]
    assert rows[1]["d_pixels"] == -30 and rows[1]["d_pp"] == pytest.approx(-30.0)
    assert rows[1]["from"]["pct"] == pytest.approx(90.0)


def test_percent_uses_each_maps_own_classified_total():
    a = {"counts": {1: 50}, "nodata": 0, "total": 50}
    b = {"counts": {1: 50}, "nodata": 0, "total": 200}
    r = compare.class_table(a, b, LEG_A, LEG_A)[0]
    assert r["from"]["pct"] == 100 and r["to"]["pct"] == 25 and r["d_pp"] == -75 and r["d_pixels"] == 0


def test_empty_map_does_not_divide_by_zero():
    a = {"counts": {}, "nodata": 9, "total": 0}
    b = {"counts": {1: 4}, "nodata": 0, "total": 4}
    r = compare.class_table(a, b, LEG_A, LEG_A)[0]
    assert r["from"]["pct"] == 0 and r["to"]["pct"] == 100


def test_names_come_from_the_from_map_then_the_to_map():
    la = [{"code": 1, "name": "agri", "color": [1, 1, 1]}]
    lb = [{"code": 1, "name": "crop", "color": [2, 2, 2]}, {"code": 3, "name": "rock", "color": [3, 3, 3]}]
    a = {"counts": {1: 1}, "nodata": 0, "total": 1}
    b = {"counts": {1: 1, 3: 1}, "nodata": 0, "total": 2}
    rows = {r["code"]: r for r in compare.class_table(a, b, la, lb)}
    assert rows[1]["name"] == "agri" and rows[3]["name"] == "rock" and rows[3]["color"] == [3, 3, 3]


def test_warnings_for_model_or_class_list_mismatch():
    assert compare.warnings("m1", "m1", LEG_A, LEG_A) == []
    assert "different models" in compare.warnings("m1", "m2", LEG_A, LEG_A)[0]
    other = [{"code": 0, "name": "water", "color": [1, 2, 3]}, {"code": 1, "name": "forest", "color": [4, 5, 6]}]
    w = compare.warnings("m1", "m1", LEG_A, other)
    assert len(w) == 1 and "class lists" in w[0] and "1" in w[0]
    assert compare.warnings(None, None, LEG_A, LEG_A) == []


# ---------------------------------------------------------------- routes
def test_compare_route_for_two_job_months(job):
    r = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["from"]["label"] == "Mar 2021" and d["to"]["label"] == "Apr 2021"
    assert d["warnings"] == []
    rows = {c["code"]: c for c in d["classes"]}
    assert rows[1]["from"]["pixels"] == 475 and rows[1]["d_pixels"] == 0
    assert rows[0]["name"] == "water" and rows[0]["color"] == [10, 20, 200]


def test_compare_route_for_paths_and_mixed_refs(job):
    p = str(job.folder / "field_202103_class.tif")
    r = job.get("/api/compare", params={"a": p, "b": f"job:{job.job_id}/202104"})
    assert r.status_code == 200 and r.json()["from"]["total"] == 575


def test_compare_route_refuses_paths_outside_and_images(job, tmp_path):
    import shutil
    outside = tmp_path / "outside_202101_class.tif"
    shutil.copy(job.folder / "field_202103_class.tif", outside)
    good = f"job:{job.job_id}/202103"
    assert job.get("/api/compare", params={"a": str(outside), "b": good}).status_code == 403
    assert job.get("/api/compare", params={"a": good, "b": str(outside)}).status_code == 403
    img = job.folder / "field_202103.tif"
    assert job.get("/api/compare", params={"a": good, "b": str(img)}).status_code == 422
    assert job.get("/api/compare", params={"a": good, "b": f"job:{job.job_id}/202105"}).status_code == 404
    assert job.get("/api/compare", params={"a": good, "b": "job:nope/202103"}).status_code == 404


def test_compare_route_with_a_corrupt_map_is_a_422(job):
    (job.folder / "field_202104_class.tif").write_bytes(b"junk")
    r = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"})
    assert r.status_code == 422


def test_viewer_payloads_carry_the_default_pair(job):
    d = job.get(f"/api/jobs/{job.job_id}/viewer").json()
    assert (d["pair"]["from"], d["pair"]["to"]) == (0, 1) and d["pair"]["note"]
    one = job.get("/api/raster/viewer", params={"path": str(job.folder / "field_202103_class.tif")}).json()
    assert one["pair"]["from"] is None and "at least two" in one["pair"]["note"]
    both = job.get("/api/raster/viewer", params=[("path", str(job.folder / "field_202104_class.tif")),
                                                 ("path", str(job.folder / "field_202103_class.tif"))]).json()
    assert (both["pair"]["from"], both["pair"]["to"]) == (0, 1) and both["months"][0]["month"] == 3
