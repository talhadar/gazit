import json

import pytest
from shapely.geometry import box

from landcover import aoi as aoi_mod
from landcover.aoi import GridTile
from landcover.cli import build_parser, run_mosaic

GRID = (GridTile("T1", 32636, box(33.0, 31.0, 34.0, 32.0)),)
AREA = {"type": "Polygon", "coordinates": [[[33.50, 31.50], [33.53, 31.50], [33.50, 31.53], [33.50, 31.50]]]}


@pytest.fixture(autouse=True)
def _grid(monkeypatch):
    monkeypatch.setattr(aoi_mod, "load_grid", lambda *a, **k: GRID)
    monkeypatch.setattr(aoi_mod, "composite_path", lambda t, y, m: type("P", (), {"exists": lambda s: False})())


def run(tmp_path, capsys, *extra, date_from="2023-11-15", date_to="2024-02-03"):
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    args = build_parser().parse_args(["mosaic", "-c", "unused.yaml", "--area", str(area),
                                      "--from", date_from, "--to", date_to, "--plan", *extra])
    code = run_mosaic(args, None)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_plan_endpoints_has_only_two_months(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys, "--endpoints")
    plan = json.loads(out)
    assert code == 0
    assert plan["months_mode"] == "endpoints"
    assert [(m["year"], m["month"]) for m in plan["months"]] == [(2023, 11), (2024, 2)]


def test_plan_without_flag_is_range(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys)
    plan = json.loads(out)
    assert code == 0
    assert plan["months_mode"] == "range"
    assert [(m["year"], m["month"]) for m in plan["months"]] == [(2023, 11), (2023, 12), (2024, 1), (2024, 2)]


def test_same_month_endpoints_is_an_error(tmp_path, capsys):
    code, out, err = run(tmp_path, capsys, "--endpoints", date_from="2024-03-01", date_to="2024-03-20")
    assert code != 0 and out == ""
    assert "2024-03" in err


def test_future_end_month_endpoints_is_an_error(tmp_path, capsys):
    code, out, err = run(tmp_path, capsys, "--endpoints", date_from="2024-03", date_to="2999-01")
    assert code != 0 and out == ""
    assert "2999-01" in err and "future" in err
