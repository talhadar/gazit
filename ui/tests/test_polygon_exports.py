"""Exports inside the polygon: ``poly=<id>`` on the Excel, bar and flow endpoints; names, info sheet, hectares, titles."""
import io
import json

import pytest
from openpyxl import load_workbook
from shapely.geometry import shape

from landcover_ui import export
from ui.tests.test_phase8 import job  # noqa: F401  (fixture reuse)
from ui.tests.test_polygon_compare import vary_second_month
from ui.tests.test_polygon_stats_endpoints import register

PNG = b"\x89PNG\r\n\x1a\n"
BOX = (0, 0, 20, 15)        # cols 0-19, rows 0-14 of the job fixture's maps: 300 pixels of 100 m2


def ids(c):
    return {"a": f"job:{c.job_id}/202103", "b": f"job:{c.job_id}/202104"}


def xl_params(c, **kw):
    return ids(c) | {"m": [ids(c)["a"], ids(c)["b"]]} | kw


def workbook(r):
    assert r.status_code == 200, r.text
    return load_workbook(io.BytesIO(r.content))


def info_rows(wb):
    ws = wb["Info"]
    return {ws.cell(i, 1).value: ws.cell(i, 2).value for i in range(1, ws.max_row + 1)}


def table(ws):
    """Header -> column values (data rows only) of a sheet whose header is row 1."""
    heads = [c.value for c in ws[1]]
    return {h: [ws.cell(r, i).value for r in range(2, ws.max_row + 1)] for i, h in enumerate(heads, 1) if h}


# ------------------------------------------------------------------ file names
def test_file_names_get_a_slugged_polygon_suffix():
    assert export.file_name("field", "202103", "202104") == "field_202103_to_202104.xlsx"
    assert export.file_name("field", "202103", "202104", "My plot (north).geojson") == \
        "field_202103_to_202104_My-plot-north.xlsx"
    assert export.chart_file_name("bars", "field", "202103", "202104", "My plot (north).geojson") == \
        "field_202103_to_202104_My-plot-north_bars.png"


def test_a_polygon_name_with_no_safe_characters_still_gives_a_header_safe_name():
    name = export.file_name("field", "202103", "202104", "שדה.geojson")
    assert name.startswith("field_202103_to_202104_polygon-") and name.endswith(".xlsx")
    name.encode("latin-1")
    assert name != export.file_name("field", "202103", "202104", "גן.geojson")        # two such polygons stay apart


def test_endpoints_name_the_files_after_the_polygon(job):
    p = register(BOX, name="plot north.geojson")
    r = job.get("/api/export/excel", params=xl_params(job, poly=p["id"]))
    assert 'filename="field_202103_to_202104_plot-north.xlsx"' in r.headers["content-disposition"]
    for kind, route in (("bars", "bar"), ("flow", "flow")):
        r = job.get(f"/api/export/{route}", params=ids(job) | {"poly": p["id"]})
        assert r.status_code == 200 and r.content.startswith(PNG), r.text
        assert f'filename="field_202103_to_202104_plot-north_{kind}.png"' in r.headers["content-disposition"]


# ------------------------------------------------------------------ unknown polygon
@pytest.mark.parametrize("route", ["excel", "bar", "flow"])
def test_unknown_polygon_is_404_on_every_export(job, route):
    params = xl_params(job) if route == "excel" else ids(job)
    r = job.get(f"/api/export/{route}", params=params | {"poly": "0123456789abcdef"})
    assert r.status_code == 404 and r.headers["x-polygon-problem"] == "unknown"


# ------------------------------------------------------------------ the info sheet
def test_info_sheet_describes_the_polygon_and_carries_its_geometry(job):
    p = register(BOX, name="plot.geojson")
    vary_second_month(job)
    info = info_rows(workbook(job.get("/api/export/excel", params=xl_params(job, poly=p["id"]))))
    assert info["Polygon"] == "plot.geojson"
    assert info["Polygon area (ha)"] == pytest.approx(p["area_m2"] / 10000)
    assert info["Counting rule"] == "Pixel centre inside polygon"
    assert info["Polygon coverage, Mar 2021 (%)"] == pytest.approx(50.0)           # 150 classified of 300
    assert info["Polygon coverage, Apr 2021 (%)"] == pytest.approx(125 / 300 * 100)
    stored = shape(json.loads(info["Polygon GeoJSON"]))
    assert stored.equals_exact(shape(p["geojson"]["geometry"]), 1e-9)       # the registered geometry, round-tripped


def test_a_geometry_too_big_for_one_cell_is_continued_in_the_rows_after_it(job):
    wb = workbook(job.get("/api/export/excel", params=xl_params(job)))
    assert "Polygon" not in info_rows(wb)               # no polygon, no polygon rows
    geo = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    cells = export.geojson_cells(geo, limit=20)
    assert len(cells) > 1 and all(len(c) <= 20 for c in cells)
    assert json.loads("".join(cells)) == geo
    assert export.geojson_cells(geo) == [json.dumps(geo, separators=(",", ":"))]


# ------------------------------------------------------------------ hectares, and parity with the rail
def test_class_stats_and_comparison_sheets_have_hectares_equal_to_pixels_times_pixel_area(job):
    p = register(BOX)
    vary_second_month(job)
    wb = workbook(job.get("/api/export/excel", params=xl_params(job, poly=p["id"])))
    series = table(wb["Class stats"])
    assert series["Pixels"] and len(series["Area (ha)"]) == len(series["Pixels"])
    for px, ha in zip(series["Pixels"], series["Area (ha)"]):
        assert ha == pytest.approx(px * 100 / 10000)           # 10 m pixels are 100 m2
    assert list(series)[:8] == ["Month", "Job", "Code", "Class", "Pixels", "% of classified", "Classified pixels",
                                "No-data pixels"]
    comp = table(wb["Comparison"])
    assert comp["Area Mar 2021 (ha)"][:2] == [pytest.approx(1.0), pytest.approx(0.5)]       # 100 and 50 pixels
    assert comp["Change (ha)"][:2] == [pytest.approx(-1.0), pytest.approx(0.75)]      # class 0: 100 -> 0 pixels; class 1: 50 -> 125


def test_exported_numbers_match_the_rail_for_the_same_months(job):
    p = register(BOX)
    vary_second_month(job)
    rail = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    stats = job.get(f"/api/jobs/{job.job_id}/stats/202103", params={"poly": p["id"]}).json()
    wb = workbook(job.get("/api/export/excel", params=xl_params(job, poly=p["id"])))
    comp = table(wb["Comparison"])
    n = len(rail["classes"])
    assert comp["Code"][:n] == [c["code"] for c in rail["classes"]]
    assert comp["Pixels Mar 2021"][:n] == [c["from"]["pixels"] for c in rail["classes"]]
    assert comp["Pixels Apr 2021"][:n] == [c["to"]["pixels"] for c in rail["classes"]]
    s = table(wb["Class stats"])
    march = [(c, px) for m, c, px in zip(s["Month"], s["Code"], s["Pixels"]) if m == "Mar 2021"]
    assert {str(c): px for c, px in march} == stats["counts"]
    px = wb["Transitions (pixels)"]
    for i, row in enumerate(rail["transitions"]["matrix"]):
        assert [px.cell(3 + i, 2 + j).value for j in range(len(row))] == row
    info = info_rows(wb)
    assert info["Pixels compared"] == rail["transitions"]["total"]
    assert info["Pixels left out (no data in one or both maps)"] == rail["transitions"]["excluded"]


def test_the_polygon_changes_the_numbers_in_the_workbook(job):
    whole = table(workbook(job.get("/api/export/excel", params=xl_params(job)))["Comparison"])["Pixels Mar 2021"]
    clipped = table(workbook(job.get("/api/export/excel",
                                     params=xl_params(job, poly=register(BOX)["id"])))["Comparison"])["Pixels Mar 2021"]
    assert clipped[:2] == [100, 50] and clipped != whole


# ------------------------------------------------------------------ charts
def test_chart_titles_say_inside_the_polygon(job):
    cmp = job.get("/api/compare", params=ids(job)).json()
    assert export.chart_title(cmp, "field") == "field: Mar 2021 to Apr 2021"
    assert export.chart_title(cmp, "field", "plot.geojson") == "field: Mar 2021 to Apr 2021, inside plot.geojson"


def test_chart_builders_take_optional_polygon_metadata(job):
    p = register(BOX, name="plot.geojson")
    cmp = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    for build in (export.build_bar_chart, export.build_flow_chart):
        plain, inside = build({"area": "field"}, cmp), build({"area": "field", "polygon": {"name": "plot.geojson"}}, cmp)
        assert plain.startswith(PNG) and inside.startswith(PNG) and plain != inside      # the title is drawn into the picture


def test_a_dollar_sign_in_the_polygon_name_is_not_mathtext(job):
    p = register(BOX, name="plot $5 and $6.geojson")
    r = job.get("/api/export/bar", params=ids(job) | {"poly": p["id"]})
    assert r.status_code == 200 and r.content.startswith(PNG)
    cmp = job.get("/api/compare", params=ids(job) | {"poly": p["id"]}).json()
    assert export.build_flow_chart({"area": "field", "polygon": {"name": "a $b$ c"}}, cmp).startswith(PNG)


def test_polygon_charts_are_built_from_the_clipped_compare(job):
    p = register(BOX)
    whole = job.get("/api/export/bar", params=ids(job)).content
    clipped = job.get("/api/export/bar", params=ids(job) | {"poly": p["id"]}).content
    assert whole.startswith(PNG) and clipped.startswith(PNG) and whole != clipped


# ------------------------------------------------------------------ without a polygon nothing changes
def test_without_poly_the_workbook_has_no_polygon_rows_or_hectare_columns(job):
    wb = workbook(job.get("/api/export/excel", params=xl_params(job)))
    assert not any("olygon" in str(k) or "rule" in str(k) for k in info_rows(wb))
    assert "Area (ha)" not in table(wb["Class stats"])
    assert not any("(ha)" in str(c.value) for c in wb["Comparison"][1])
    assert 'filename="field_202103_to_202104.xlsx"' in job.get("/api/export/excel",
                                                               params=xl_params(job)).headers["content-disposition"]


# ------------------------------------------------------------------ problems with the polygon
@pytest.mark.parametrize("route", ["excel", "bar", "flow"])
def test_a_sub_pixel_polygon_is_422_on_every_export(job, route):
    p = register((10.1, 10.1, 10.4, 10.4))
    r = job.get(f"/api/export/{route}", params=(xl_params(job) if route == "excel" else ids(job)) | {"poly": p["id"]})
    assert r.status_code == 422 and r.headers["x-polygon-problem"] == "too-small"


# ------------------------------------------------------------------ the page
def test_the_export_request_carries_the_polygon(job):
    """No JS runner here, so pin the wiring: the export URL appends the polygon the same way compare and stats do."""
    js = job.get("/static/app.js").text
    export_fn = js[js.index("async function exportFile"):]
    export_fn = export_fn[:export_fn.index("Object.entries(EX)")]
    assert "/api/export/${route}?${q}${polyParam()}" in export_fn
    assert "rejectPolygon(" in export_fn       # a polygon the server refuses is cleared, as on Compare
