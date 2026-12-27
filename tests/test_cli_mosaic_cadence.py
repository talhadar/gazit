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
    monkeypatch.setattr(aoi_mod, "listed_composites", lambda: lambda t, y, m: False)   # nothing is cached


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
    assert seen[-1]["yearly_months"] is None and seen[-1]["buffer_px"] == cm.PREDICT_BUFFER_PX
    assert run_mosaic(build_parser().parse_args(base + ["--lag-months", "202110"]), None) == 2
    assert "--classify" in capsys.readouterr().err
    two = ["mosaic", "-c", "u.yaml", "--area", str(area), "--from", "2022-01", "--to", "2022-02",
           "--out-dir", str(tmp_path / "out2")]
    assert run_mosaic(build_parser().parse_args(two + seasonal), None) == 2
    assert "one month" in capsys.readouterr().err
    bad = [a if a != "202110" else "2021-10" for a in seasonal]
    assert run_mosaic(build_parser().parse_args(base + bad), None) == 2
    assert "YYYYMM" in capsys.readouterr().err


def test_yearly_cli_passes_each_rolling_window(tmp_path, monkeypatch):
    from landcover import classify_month as cm
    from landcover.predict import window_months
    seen = []
    def fake(*args, **kwargs):
        seen.append((args[2], args[3], kwargs))
        return cm.ClassifiedMonth(tmp_path / "q", tmp_path / "c", tmp_path / "s", {})
    def predictor(*args):
        def run(*args, **kwargs):
            pass
        return run, 20
    monkeypatch.setattr(cm, "classify_month", fake)
    monkeypatch.setattr(cm, "yearly_predictor", predictor)
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps(AREA), encoding="utf-8")
    args_list = ["mosaic", "-c", "u.yaml", "--area", str(area), "--from", "2024-01",
                 "--to", "2024-02", "--out-dir", str(tmp_path / "out"), "--classify",
                 "--model-kind", "yearly", "--model-run", "r", "--model-config", "v1.yaml", "--no-publish"]
    args = build_parser().parse_args(args_list)
    assert run_mosaic(args, None) == 0
    assert [(y, m) for y, m, _ in seen] == [(2024, 1), (2024, 2)]
    for y, m, kw in seen:
        assert kw["yearly_months"] == window_months(y, m)
        assert kw["buffer_px"] == 20 and kw["publish"] is False and kw["urban_greenery"] is False
    seen.clear()
    assert run_mosaic(build_parser().parse_args(args_list + ["--urban-greenery"]), None) == 0
    assert seen and all(kw["urban_greenery"] is True for *_, kw in seen)
    single = [a for a in args_list if a not in ("--model-kind", "yearly")] + ["--urban-greenery"]
    assert run_mosaic(build_parser().parse_args(single), None) == 2


def test_yearly_cli_end_to_end_and_missing_input(tmp_path, monkeypatch, capsys):
    import numpy as np
    import rasterio
    from pathlib import Path
    from rasterio.crs import CRS
    from shapely.geometry import shape
    from landcover import predict
    from landcover.cli import main
    from landcover.composite_io import _write_cog
    from landcover.config import load_config
    from landcover.features import feature_names
    from landcover.mosaic import project_geometry, target_grid
    from landcover.paths import composite_path
    from landcover.predict import window_months
    from tests.conftest import make_run, writing

    class Model:
        def predict_proba(self, x):
            return np.tile([0.0, 1.0, 0.0, 0.0], (len(x), 1))
    class Backend:
        def load(self, *args, **kwargs):
            return Model()
    monkeypatch.setattr(predict, "get_backend", lambda name: Backend())
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "v1.yaml"
    cfg = load_config(cfg_path)
    make_run("cli-yearly", {"backend": "lightgbm", "model_file": "model.txt",
                            "features": feature_names(cfg.features.groups),
                            "classes": cfg.classes.names}, {"model.txt": "unused"})
    area = {"type": "Polygon", "coordinates": [[[33.5, 31.5], [33.501, 31.5], [33.501, 31.501],
                                                    [33.5, 31.501], [33.5, 31.5]]]}
    area_file = tmp_path / "area.geojson"
    area_file.write_text(json.dumps(area), encoding="utf-8")
    tr, h, w = target_grid(project_geometry(shape(area), 4326, 32636), 16)
    data = np.full((7, h, w), 1000, np.int16)
    data[5], data[6] = 7, 0
    for y, m in window_months(2024, 1):
        with writing(composite_path("T1", y, m)) as path:
            _write_cog(path, data, tr, CRS.from_epsg(32636))
    out = tmp_path / "out"
    argv = ["mosaic", "--config", str(cfg_path), "--area", str(area_file), "--name", "test",
            "--from", "2024-01", "--to", "2024-01", "--out-dir", str(out), "--classify",
            "--model-kind", "yearly", "--model-run", "cli-yearly", "--model-config", str(cfg_path),
            "--no-publish", "--mosaic-cache", str(tmp_path / "cache")]
    assert main(argv) == 0
    assert len(list((tmp_path / "cache").glob("test_*.tif"))) == 12
    with rasterio.open(out / "test_202401_class.tif") as ds:
        assert 1 in ds.read(1) and set(np.unique(ds.read(1))) <= {1, 255}
    assert json.loads((out / "test_202401.stats.json").read_text())["window_months"] == [
        f"{y}{m:02d}" for y, m in window_months(2024, 1)]
    composite_path("T1", 2023, 12).delete()
    assert main(argv) == 1
    assert "T1 2023-12" in capsys.readouterr().err
