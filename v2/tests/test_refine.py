import json
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import make_run
import rasterio
from rasterio.transform import from_origin

from landcover.backends import get_backend
from landcover.config import load_config
from landcover.paths import artifact
from landcover.runs import read_manifest
from landcover_v2.builtup_config import BuiltupConfig, Prediction, load_builtup_config
from landcover_v2.cli import build_parser
from landcover_v2.features import feature_names
from landcover_v2.predict import predict_image
from landcover_v2.refine import (check_refine_manifest, refine_codes, refine_image, refined_colormap)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "single.yaml")
BCFG = load_builtup_config(ROOT / "configs" / "builtup.yaml")
G1 = list(CFG.features.groups)
G2 = ["single_bands", "single_fine", "single_month"]
HM = {v: k for k, v in CFG.classes.names.items()}["human_made"]


def _img(path, h=40, w=60, seed=1):
    rng = np.random.default_rng(seed)
    img = rng.integers(200, 3000, (7, h, w)).astype(np.int16)
    img[6] = (rng.random((h, w)) < 0.05) * 2
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=7, dtype="int16",
                       crs="EPSG:32636", transform=from_origin(500000, 3500000, 10, 10)) as d:
        d.write(img)
    return img


def _runs(tmp_path, parent_name="stage1", n_classes=4):
    be = get_backend("lightgbm")
    rng = np.random.default_rng(0)
    scratch = tmp_path / "models"
    scratch.mkdir()
    names1, names2 = feature_names(G1), feature_names(G2)
    X1 = rng.uniform(200, 3000, size=(300, len(names1))).astype(np.float32)
    y1 = np.where(X1[:, 0] > 1600, HM, 3)  # stage 1 splits on B02, so both human_made and other occur
    y1[:20] = np.arange(20) % 2
    m1 = be.fit(be.full_params({"num_leaves": 7}, 4, 0), X1, y1, rounds=20)
    m2 = be.fit(be.full_params({"num_leaves": 7}, 2, 0), rng.uniform(200, 3000, size=(300, len(names2))).astype(np.float32),
                rng.integers(0, 2, 300), rounds=20)
    d1, d2 = scratch / "m1", scratch / "m2"
    d1.mkdir()
    d2.mkdir()
    f1, f2 = m1.save(d1), m2.save(d2)
    s1 = make_run(parent_name, {"kind": "single_image", "backend": "lightgbm", "model_file": f1, "features": names1,
                                "classes": CFG.classes.names, "nodata": 255, "config_hash": "abc"},
                  {f1: (d1 / f1).read_bytes()})
    stage2 = {"kind": "builtup_stage2", "backend": "lightgbm", "model_file": f2, "features": names2,
              "feature_groups": G2, "parent_run": parent_name, "parent_config_hash": "abc",
              "output_codes": {"building": 4, "other_human_made": 5}, "overture_release": "r1"}
    s2 = make_run("stage2", stage2, {f2: (d2 / f2).read_bytes()})
    return s1, s2, stage2


def test_thresholds_give_codes_4_5_2():
    rule = Prediction(building_min=0.6, other_max=0.4)
    out = refine_codes(np.array([0.0, 0.4, 0.41, 0.59, 0.6, 1.0]), rule, HM)
    assert out.tolist() == [5, 5, HM, HM, 4, 4]
    assert refine_codes(np.array([0.5]), Prediction(building_min=0.5, other_max=0.5), HM).tolist() == [4]
    with pytest.raises(ValueError):
        Prediction(building_min=0.3, other_max=0.7)


def test_prediction_thresholds_do_not_change_fingerprints():
    other = BuiltupConfig.model_validate({**BCFG.model_dump(mode="json"),
                                          "prediction": {"building_min": 0.8, "other_max": 0.2}})
    assert other.label_fingerprint() == BCFG.label_fingerprint()
    assert other.sample_fingerprint() == BCFG.sample_fingerprint()


def test_colormap_extended_and_stage1_unchanged():
    cm = refined_colormap()
    assert {4, 5} <= set(cm) and all(cm[k] for k in (0, 1, 2, 3, 255))
    from landcover.predict import COLORMAP
    assert 4 not in COLORMAP and 5 not in COLORMAP


def test_parent_run_check(tmp_path):
    s1, s2, stage2 = _runs(tmp_path)
    stage1 = read_manifest(s1)
    check_refine_manifest(stage2, stage1, s1, CFG)
    with pytest.raises(ValueError, match="parent run"):
        check_refine_manifest(stage2, stage1, "other_run", CFG)
    with pytest.raises(ValueError, match="config hash"):
        check_refine_manifest(stage2, {**stage1, "config_hash": "zzz"}, s1, CFG)
    with pytest.raises(ValueError, match="not a stage-2"):
        check_refine_manifest({**stage2, "kind": "single_image"}, stage1, s1, CFG)
    with pytest.raises(ValueError, match="collide"):
        check_refine_manifest({**stage2, "output_codes": {"building": 2, "other_human_made": 5}}, stage1, s1, CFG)


def test_refine_image_end_to_end_and_window(tmp_path):
    s1, s2, _ = _runs(tmp_path)
    img_p = tmp_path / "36RXV_202106.tif"
    img = _img(img_p)
    out = refine_image(img_p, CFG, BCFG, s1, s2, workers=1, block=16)
    assert out.key == "stage2/refined/36RXV_202106_refined_class.tif"
    with out.read() as lp, rasterio.open(lp) as d:
        refined = d.read(1)
        assert d.colormap(1)[4] == tuple(refined_colormap()[4])
    base = predict_image(img_p, CFG, s1, workers=1)
    assert base.key == "stage1/single/36RXV_202106_class.tif"
    with base.read() as lp, rasterio.open(lp) as d:
        stage1 = d.read(1)
    hm = stage1 == HM
    assert hm.any() and (~hm).any()
    # outside stage-1 human_made nothing changes; inside, only 2/4/5 appear
    np.testing.assert_array_equal(refined[~hm], stage1[~hm])
    assert set(np.unique(refined[hm])) <= {HM, 4, 5} and (refined[hm] != HM).any()
    # probability raster: written only where stage 2 ran (human_made and valid)
    proba_p = out.sibling(out.name.replace("_refined_class", "_building_proba"))
    with proba_p.read() as lp, rasterio.open(lp) as d:
        proba = d.read(1)
    ran = hm & (img[6] < 2)
    assert (proba[ran] <= 100).all() and (proba[~ran] == 255).all()
    np.testing.assert_array_equal(refined[ran] == 4, proba[ran] >= 60)
    np.testing.assert_array_equal(refined[ran] == 5, proba[ran] <= 40)
    man = out.sibling(out.name.replace("_class.tif", ".json")).read_json()
    assert man["stage1_run"] == "stage1" and man["stage2_run"] == "stage2"  # run ids, not paths
    assert man["classes"]["4"] == "building" and man["classes"]["5"] == "other_human_made"
    assert man["builtup_codes"] == [HM, 4, 5] and man["thresholds"]["building_min"] == 0.6

    # window mode gives the same labels as the same area of the full prediction
    out_w = refine_image(img_p, CFG, BCFG, s1, s2, window=(20, 10, 30, 25), workers=1, block=8)
    with out_w.read() as lp, rasterio.open(lp) as d:
        win = d.read(1)
    np.testing.assert_array_equal(win, refined[10:35, 20:50])


def test_refine_refuses_mismatched_parent_before_predicting(tmp_path):
    s1, s2, _ = _runs(tmp_path)
    other = make_run("other", read_manifest(s1) | {"manifest_version": 2}, {"model.txt": (s1 / "model.txt").read_text()})
    img_p = tmp_path / "36RXV_202106.tif"
    _img(img_p)
    with pytest.raises(ValueError, match="parent run"):
        refine_image(img_p, CFG, BCFG, other, s2, workers=1)
    assert not artifact("predictions", "other/single").list().objects


def test_without_refine_the_cli_has_no_refine_effect():
    a = build_parser().parse_args(["predict", "-c", "x.yaml", "--run", "r", "-i", "a.tif"])
    assert a.refine_run is None
    b = build_parser().parse_args(["predict", "-c", "x.yaml", "--run", "r", "-i", "a.tif", "--refine-run", "s2"])
    assert b.refine_run == "s2"
