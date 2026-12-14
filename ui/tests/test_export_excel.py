"""Phase 8: Excel export of a comparison. Synthetic rasters, no network, no browser."""
import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("openpyxl")
from openpyxl import load_workbook  # noqa: E402

from landcover_ui import export  # noqa: E402

from ui.tests.test_phase6 import write  # noqa: E402,F401
from ui.tests.test_phase8 import job, write_class  # noqa: E402,F401


def _wb(r):
    assert r.status_code == 200, r.text
    return load_workbook(io.BytesIO(r.content))


def _params(job, **kw):
    p = {"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104", "m": [f"job:{job.job_id}/202103", f"job:{job.job_id}/202104"]}
    return p | kw


def test_workbook_has_five_sheets_and_numbers_match_the_panel(job):
    cmp = job.get("/api/compare", params={"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"}).json()
    r = job.get("/api/export/excel", params=_params(job))
    wb = _wb(r)
    assert wb.sheetnames == ["Info", "Class stats", "Comparison", "Transitions (pixels)", "Transitions (row %)"]
    ws = wb["Comparison"]
    for i, c in enumerate(cmp["classes"], 2):
        assert [ws.cell(i, k).value for k in (1, 3, 5, 7)] == [c["code"], c["from"]["pixels"], c["to"]["pixels"], c["d_pixels"]]
        assert ws.cell(i, 8).value == pytest.approx(c["d_pp"])
    t = cmp["transitions"]
    px = wb["Transitions (pixels)"]
    for i, row in enumerate(t["matrix"]):
        assert [px.cell(3 + i, 2 + j).value for j in range(len(row))] == row
        assert px.cell(3 + i, 2 + len(row)).value == sum(row)
    pc = wb["Transitions (row %)"]
    assert pc.cell(3, 2).value == pytest.approx(t["matrix"][0][0] / sum(t["matrix"][0]) * 100)


def test_yearly_human_made_is_in_comparison_and_time_series(job):
    store = job.svc.get().store
    j = store.load(job.job_id)
    j["model"]["kind"] = "yearly"
    j["model"]["classes"]["2"] = "human_made"
    store.save(j)
    wb = _wb(job.get("/api/export/excel", params=_params(job)))
    rows = list(wb["Comparison"].values)
    row = next(row for row in rows[1:] if row[0] == 2)
    assert row[1] == "human_made" and row[2] == row[4] == 25
    assert any("human_made" in row and 25 in row for row in list(wb["Class stats"].values)[1:])


def test_cells_are_numbers_not_text(job):
    wb = _wb(job.get("/api/export/excel", params=_params(job)))
    first_number_col = {"Class stats": 5, "Comparison": 3, "Transitions (pixels)": 2, "Transitions (row %)": 2}
    first_row = {"Class stats": 2, "Comparison": 2, "Transitions (pixels)": 3, "Transitions (row %)": 3}
    for name, col in first_number_col.items():
        for row in wb[name].iter_rows(min_row=first_row[name], min_col=col):
            for c in row:
                if c.value is not None:
                    assert isinstance(c.value, (int, float)), (name, c.coordinate, c.value)


def test_time_series_covers_all_loaded_months_not_only_the_pair(job):
    third = job.folder / "field_202105_class.tif"
    write_class(third)
    a, b = f"job:{job.job_id}/202103", f"job:{job.job_id}/202104"
    ws = _wb(job.get("/api/export/excel", params={"a": a, "b": b, "m": [a, b, str(third)]}))["Class stats"]
    assert {ws.cell(i, 1).value for i in range(2, ws.max_row + 1)} == {"Mar 2021", "Apr 2021", "May 2021"}
    assert ws.cell(2, 7).value > 0


def test_file_name_has_area_and_months(job):
    r = job.get("/api/export/excel", params=_params(job))
    assert 'filename="field_202103_to_202104.xlsx"' in r.headers["content-disposition"]
    assert export.file_name("a b/c", "2020-01", "2021-01") == "a-b-c_2020-01_to_2021-01.xlsx"


def test_info_sheet_records_pair_choice_and_exclusions(job):
    ws = _wb(job.get("/api/export/excel", params=_params(job, how="hand", note="Chosen by hand: x"))).active
    info = {ws.cell(i, 1).value: ws.cell(i, 2).value for i in range(1, ws.max_row + 1)}
    assert info["Area"] == "field" and info["How the pair was picked"] == "Chosen by hand"
    assert info["Pair note"] == "Chosen by hand: x" and info["From model"] == "v2_new"
    assert isinstance(info["Pixels left out (no data in one or both maps)"], int)


def test_different_grids_drop_transition_sheets_and_say_why(job):
    write(job.folder / "field_202104_class.tif", np.ones((10, 10)), origin=(800000.0, 3600000.0))
    wb = _wb(job.get("/api/export/excel", params=_params(job)))
    assert wb.sheetnames == ["Info", "Class stats", "Comparison"]
    info = {wb["Info"].cell(i, 1).value: wb["Info"].cell(i, 2).value for i in range(1, 40)}
    assert "Not included" in info["Transitions"] and "grid" in info["Transitions"]


def test_bad_requests_are_refused(job, tmp_path):
    assert job.get("/api/export/excel", params=_params(job, how="x")).status_code == 422
    assert job.get("/api/export/excel", params={"a": "/etc/passwd", "b": "/etc/hosts"}).status_code in (403, 404, 422)
    assert job.get("/api/export/excel", params=_params(job, m=["/etc/passwd"])).status_code in (403, 404, 422)
