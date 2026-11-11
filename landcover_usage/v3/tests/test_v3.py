import json
import shlex

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from landcover_v3 import core


def test_png_signature_and_size():
    b = core.png_bytes(np.zeros((4, 6, 3), np.uint8))
    assert b[:8] == b"\x89PNG\r\n\x1a\n"


def test_preview_and_info(tmp_path):
    p = tmp_path / "T_202106.tif"
    with rasterio.open(p, "w", driver="GTiff", width=300, height=200, count=7, dtype="int16",
                       crs="EPSG:32636", transform=from_origin(0, 0, 10, 10)) as d:
        d.write(np.random.randint(1, 3000, (7, 200, 300)).astype("int16"))
    assert core.preview_png(p, max_size=100)[:4] == b"\x89PNG"
    i = core.info(p)
    assert (i["width"], i["height"], i["month"]) == (300, 200, 6)


def test_command_matches_v2_cli_and_clamps():
    w = core.clamp_window([290, 190, 50, 50], 300, 200)
    assert w == (290, 190, 10, 10)
    cmd = shlex.split(core.build_command("data/composites/36RXV/36RXV_202106.tif", "runs/v2_x", w))
    assert cmd[:2] == ["v2/run.sh", "predict"] and "-m" not in cmd
    assert cmd[cmd.index("--window") + 1:cmd.index("--window") + 5] == ["290", "190", "10", "10"]
    assert "-m" in shlex.split(core.build_command("a/b.tif", "runs/v2_x", w, month=3))


def _fake_root(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    runs = tmp_path / "runs"
    for name, kind in (("v2_a", "single_image"), ("v2b_20260101T000000_aa", "builtup_stage2"), ("v2b_20260202T000000_bb", "builtup_stage2"),
                       ("v2b_bad", "single_image")):
        (runs / name).mkdir(parents=True)
        (runs / name / "model.txt").write_text("m")
        (runs / name / "manifest.json").write_text(json.dumps({"kind": kind}))
    return runs


def test_list_runs_separates_stage1_and_stage2(tmp_path, monkeypatch):
    _fake_root(tmp_path, monkeypatch)
    assert core.list_runs() == ["runs/v2_a"]
    assert core.list_refine_runs() == ["runs/v2b_20260202T000000_bb", "runs/v2b_20260101T000000_aa"]


def test_refine_option_added_only_when_chosen():
    w = (1, 2, 30, 40)
    base = core.build_command("data/composites/36RXV/36RXV_202106.tif", "runs/v2_x", w)
    assert "--refine-run" not in base
    assert core.build_command("data/composites/36RXV/36RXV_202106.tif", "runs/v2_x", w, refine_run=None) == base
    assert core.build_command("data/composites/36RXV/36RXV_202106.tif", "runs/v2_x", w, refine_run="") == base
    cmd = shlex.split(core.build_command("data/composites/36RXV/36RXV_202106.tif", "runs/v2_x", w,
                                         refine_run="runs/v2b_y"))
    assert cmd[cmd.index("--refine-run") + 1] == "runs/v2b_y"
    assert shlex.split(base) == [c for c in cmd if c not in ("--refine-run", "runs/v2b_y")]


def test_rgba_png_and_probability_colours():
    assert core.png_bytes(np.zeros((2, 3, 4), np.uint8))[:8] == b"\x89PNG\r\n\x1a\n"
    rgba = core.proba_rgba(np.array([[0, 100, 255]], np.uint8))
    assert rgba[0, 0, 2] > rgba[0, 0, 0] and rgba[0, 1, 0] > rgba[0, 1, 2]  # blue = other, red = building
    assert rgba[0, 0, 3] > 0 and rgba[0, 2, 3] == 0                         # 255 (stage 2 did not run) is transparent


def _write_layer(d, name, arr, window, colormap=None):
    d.mkdir(parents=True, exist_ok=True)
    with rasterio.open(d / name, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="uint8", nodata=255, crs="EPSG:32636", transform=from_origin(0, 0, 10, 10)) as ds:
        ds.write(arr, 1)
        if colormap:
            ds.write_colormap(1, colormap)
    (d / name.replace("_building_proba.tif", "_refined.json")).write_text(json.dumps({"window": window}))


def test_layers_listed_and_served(tmp_path, monkeypatch):
    runs = _fake_root(tmp_path, monkeypatch)
    out = runs / "v2b_20260202T000000_bb" / "predictions_refined"
    p = np.array([[0, 50], [100, 255]], np.uint8)
    _write_layer(out, "36RXV_202106_win5_6_2x2_building_proba.tif", p, [5, 6, 2, 2])
    _write_layer(out, "36RXV_202106_building_proba.tif", p, None)
    _write_layer(out, "36RXV_2021060_building_proba.tif", p, None)  # different composite sharing a prefix
    _write_layer(out, "36RXV_202107_building_proba.tif", p, None)
    with rasterio.open(out / "36RXV_202106_win5_6_2x2_refined_class.tif", "w", driver="GTiff", height=2, width=2,
                       count=1, dtype="uint8", crs="EPSG:32636", transform=from_origin(0, 0, 10, 10)) as d:
        d.write(np.array([[4, 5], [2, 4]], np.uint8), 1)
        d.write_colormap(1, {2: (1, 1, 1, 255), 4: (150, 20, 20, 255), 5: (240, 140, 60, 255)})
    layers = core.list_layers("data/composites/36RXV/36RXV_202106.tif", "runs/v2b_20260202T000000_bb")
    assert sorted((l["name"], tuple(l["window"] or ())) for l in layers) == [
        ("36RXV_202106_building_proba.tif", ()), ("36RXV_202106_win5_6_2x2_building_proba.tif", (5, 6, 2, 2))]
    assert core.layer_png("runs/v2b_20260202T000000_bb", "36RXV_202106_win5_6_2x2_building_proba.tif")[:4] == b"\x89PNG"
    assert core.layer_png("runs/v2b_20260202T000000_bb", "36RXV_202106_win5_6_2x2_building_proba.tif", "class")[:4] == b"\x89PNG"
    for bad in ("../../etc/passwd", "36RXV_nope_building_proba.tif", "x.tif"):
        with pytest.raises(ValueError):
            core.layer_png("runs/v2b_20260202T000000_bb", bad)
    with pytest.raises(ValueError):
        core.list_layers("a/b_202106.tif", "runs/v2_a")      # not a stage-2 run
    with pytest.raises(ValueError):
        core.resolve_refine_run("../outside")
