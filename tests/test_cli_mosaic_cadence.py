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
    frm = ["--from", date_from] if date_from else []
    args = build_parser().parse_args(["mosaic", "-c", "unused.yaml", "--area", str(area),
                                      *frm, "--to", date_to, "--plan", *extra])
    code = run_mosaic(args, None)
    out = capsys.readouterr()
    return code, out.out, out.err


def months(out):
    return [(m["year"], m["month"]) for m in json.loads(out)["months"]]


def test_default_is_monthly(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys)
    plan = json.loads(out)
    assert code == 0 and plan["every_months"] == 1
    assert months(out) == [(2023, 11), (2023, 12), (2024, 1), (2024, 2)]


def test_every_6_to_2026_10_from_default_start(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys, "--every", "6", date_from=None, date_to="2026-10")
    plan = json.loads(out)
    assert code == 0 and (plan["every_months"], plan["start"], plan["end"]) == (6, "2020-01", "2026-10")
    assert len(plan["months"]) == 14 and months(out)[0] == (2020, 1) and months(out)[-1] == (2026, 7)


def test_every_12_with_custom_start(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys, "--every", "12", date_from="2022-03", date_to="2024-12")
    assert code == 0 and months(out) == [(2022, 3), (2023, 3), (2024, 3)]


def test_endpoints_flag_is_gone():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["mosaic", "-c", "x.yaml", "--area", "a", "--to", "2024-02", "--endpoints"])


def test_every_rejects_other_values():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["mosaic", "-c", "x.yaml", "--area", "a", "--to", "2024-02", "--every", "3"])


def test_end_before_first_sample_warns_and_plans_nothing(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys, date_from=None, date_to="2019-06")
    plan = json.loads(out)
    assert code == 0 and plan["months"] == []
    assert any("before the first sample" in w for w in plan["warnings"])


def test_empty_plan_without_plan_flag_is_an_error(tmp_path, capsys):
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    args = build_parser().parse_args(["mosaic", "-c", "unused.yaml", "--area", str(area), "--to", "2019-06",
                                      "--out-dir", str(tmp_path / "out")])
    assert run_mosaic(args, None) == 2
    assert "nothing to build" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_reuse_and_publish_flags_reach_classify_month(tmp_path, monkeypatch):
    from landcover import classify_month as cm
    from landcover.cli import run_mosaic
    seen = []

    def fake(aoi, tiles, year, month, out_dir, name, predictor, **kw):
        seen.append(kw)
        out_dir.joinpath(f"{name}_{year}{month:02d}_quality.tif").write_bytes(b"x")
        return cm.ClassifiedMonth(out_dir / "q.tif", out_dir / "c.tif", out_dir / "s.json", {})

    monkeypatch.setattr(cm, "classify_month", fake)
    monkeypatch.setattr(cm, "v2_predictor", lambda *a, **k: object())
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    base = ["mosaic", "-c", "u.yaml", "--area", str(area), "--from", "2024-01", "--to", "2024-01",
            "--out-dir", str(tmp_path / "out"), "--classify", "--model-run", "runs/m1", "--model-config", "v2.yaml"]
    for extra, reuse, publish in [([], True, True), (["--no-reuse"], False, True), (["--no-publish"], True, False)]:
        run_mosaic(build_parser().parse_args(base + extra), None)
        assert seen[-1]["model_run"] == "runs/m1" and seen[-1]["refine_run"] is None
        assert (seen[-1]["reuse"], seen[-1]["publish"]) == (reuse, publish)


def test_reuse_flags_need_classify(tmp_path, capsys):
    from landcover.cli import run_mosaic
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    args = build_parser().parse_args(["mosaic", "-c", "u.yaml", "--area", str(area), "--to", "2024-01",
                                      "--from", "2024-01", "--out-dir", str(tmp_path / "o"), "--no-reuse"])
    assert run_mosaic(args, None) == 2 and "--classify" in capsys.readouterr().err


def test_lag_months_reach_classify_month_and_need_classify_and_one_month(tmp_path, monkeypatch, capsys):
    from landcover import classify_month as cm
    from landcover.cli import run_mosaic
    seen = []

    def fake(aoi, tiles, year, month, out_dir, name, predictor, **kw):
        seen.append(kw)
        return cm.ClassifiedMonth(out_dir / "q.tif", out_dir / "c.tif", out_dir / "s.json", {})

    monkeypatch.setattr(cm, "classify_month", fake)
    monkeypatch.setattr(cm, "v2_predictor", lambda *a, **k: object())
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    base = ["mosaic", "-c", "u.yaml", "--area", str(area), "--from", "2022-01", "--to", "2022-01",
            "--out-dir", str(tmp_path / "out")]
    seasonal = ["--classify", "--model-run", "runs/s1", "--model-config", "v2.yaml",
                "--lag-months", "202110", "202107", "202104"]
    assert run_mosaic(build_parser().parse_args(base + seasonal), None) == 0
    assert seen[-1]["lag_months"] == [(2021, 10), (2021, 7), (2021, 4)]
    run_mosaic(build_parser().parse_args(base + ["--classify", "--model-run", "r", "--model-config", "v2.yaml"]), None)
    assert seen[-1]["lag_months"] is None                                  # single-image jobs: nothing changes
    assert run_mosaic(build_parser().parse_args(base + ["--lag-months", "202110"]), None) == 2
    assert "--classify" in capsys.readouterr().err
    two = ["mosaic", "-c", "u.yaml", "--area", str(area), "--from", "2022-01", "--to", "2022-02",
           "--out-dir", str(tmp_path / "out2")]
    assert run_mosaic(build_parser().parse_args(two + seasonal), None) == 2
    assert "one month" in capsys.readouterr().err
    bad = [a if a != "202110" else "2021-10" for a in seasonal]
    assert run_mosaic(build_parser().parse_args(base + bad), None) == 2
    assert "YYYYMM" in capsys.readouterr().err
