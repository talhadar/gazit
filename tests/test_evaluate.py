import json
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import make_run, writing

from landcover.config import load_config
from landcover.evaluate import (aggregate, area_weighted_metrics, compare_maps, confusion,
                                load_test_polygons, metrics_from_cm)

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
ND = 255


def test_metrics_from_cm():
    ref = np.array([0, 0, 1, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 0, 2])
    m = metrics_from_cm(confusion(ref, pred, 4))
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["precision"][0] == 0.5 and m["recall"][1] == pytest.approx(2 / 3, abs=1e-4)
    assert m["precision"][3] is None  # class absent


def test_area_weighted_matches_hand_calculation():
    # reference x mapped; class 0 mapped area 90%, class 1 10%
    cm = np.array([[9, 1], [1, 9]])  # 10 samples per map class: 90% / 90% correct
    r = area_weighted_metrics(cm, np.array([900, 100]))
    assert r["area_weighted_accuracy"] == pytest.approx(0.9)
    cm = np.array([[10, 5], [0, 5]])  # map class 0 perfect, map class 1 half wrong
    r = area_weighted_metrics(cm, np.array([900, 100]))
    assert r["area_weighted_accuracy"] == pytest.approx(0.9 * 1 + 0.1 * 0.5)


def test_compare_maps_and_disagreement_split():
    pred = np.array([0, 1, 2, 3, ND])
    wc = np.array([0, 1, 1, ND, 0])
    es = np.array([0, 2, 1, 3, 0])
    out = compare_maps(pred, {"worldcover": wc, "esri": es}, 4, ND)
    assert out["worldcover"]["pixels"] == 3 and out["worldcover"]["agreement"] == pytest.approx(2 / 3, abs=1e-4)
    d = out["products_disagree"]
    assert d["pixels"] == 1 and d["model_matches_worldcover"] == 1 and d["model_matches_neither"] == 0


def test_aggregate_sums_tiles():
    def tile(cm):
        return {"weak_labels": metrics_from_cm(np.array(cm)), "map_area_pixels": [1, 1],
                "vs_products": {"worldcover": {"pixels": 2, "agreement": 1.0,
                                               "confusion_matrix_product_vs_model": cm}}}
    agg = aggregate([tile([[2, 0], [0, 2]]), tile([[0, 2], [2, 0]])], 2)
    assert agg["weak_labels"]["accuracy"] == 0.5 and agg["weak_labels"]["n"] == 8
    assert agg["vs_products"]["worldcover"]["agreement"] == 0.5


def _geo(props):
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]}}


def test_load_test_polygons_validates(tmp_path):
    f = tmp_path / "t.geojson"
    f.write_text(json.dumps({"features": [_geo({"id": 1, "class": "water"}), _geo({"id": 2, "class": "other"})]}))
    assert [(i, c) for _, i, c in load_test_polygons(f, CFG)] == [(1, 0), (2, 3)]
    for bad in ({"id": 1, "class": "lava"}, {"class": "water"}):
        f.write_text(json.dumps({"features": [_geo(bad)]}))
        with pytest.raises(ValueError):
            load_test_polygons(f, CFG)
    f.write_text(json.dumps({"features": [_geo({"id": 1, "class": "water"})] * 2}))
    with pytest.raises(ValueError, match="duplicate"):
        load_test_polygons(f, CFG)


def test_test_set_must_differ_from_training_hand_labels():
    raw = CFG.model_dump(mode="json")
    raw["hand_labels"]["path"] = raw["evaluation"]["test_set"] = "x.geojson"
    with pytest.raises(ValueError, match="differ"):
        type(CFG).model_validate(raw)


def test_evaluation_setting_does_not_change_config_hash():
    raw = CFG.model_dump(mode="json")
    raw["evaluation"]["test_set"] = "foo.geojson"
    assert type(CFG).model_validate(raw).hash() == CFG.hash()


def test_evaluate_end_to_end(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    import landcover.evaluate as ev
    monkeypatch.setattr(ev, "build_labels", lambda *a, **k: None)
    run = make_run("r1")
    tf = from_origin(30.0, 31.0, 0.001, 0.001)
    kw = dict(driver="GTiff", crs="EPSG:4326", transform=tf, height=10, width=10)
    pred = np.zeros((10, 10), np.uint8)
    pred[:, 5:] = 1
    pred[0, 0] = ND
    from landcover.paths import label_codes_path, prediction_path
    pp = prediction_path(run, "36RUV", 2021)
    with writing(pp) as ppl, rasterio.open(ppl, "w", dtype="uint8", count=1, nodata=ND, **kw) as d:
        d.write(pred, 1)
    wc, es = np.full((10, 10), 80, np.uint8), np.full((10, 10), 1, np.uint8)  # all water
    wc[:, 5:], es[:, 5:] = 40, 5  # right half agricultural
    cp = label_codes_path("36RUV", 2021)
    with writing(cp) as cpl, rasterio.open(cpl, "w", dtype="uint8", count=2, **kw) as d:
        d.write(wc, 1)
        d.write(es, 2)
    ts = tmp_path / "t.geojson"
    box = lambda x0, x1: {"type": "Polygon", "coordinates": [[[x0, 30.99], [x1, 30.99], [x1, 30.995], [x0, 30.995], [x0, 30.99]]]}  # noqa: E731
    ts.write_text(json.dumps({"features": [
        {"type": "Feature", "properties": {"id": 1, "class": "water"}, "geometry": box(30.0005, 30.0025)},
        {"type": "Feature", "properties": {"id": 2, "class": "agricultural"}, "geometry": box(30.0065, 30.0085)}]}))
    raw = CFG.model_dump(mode="json")
    raw["evaluation"]["test_set"] = str(ts)
    cfg = type(CFG).model_validate(raw)
    report = ev.evaluate(["36RUV"], 2021, cfg, "r1").with_suffix(".json").read_json()
    assert report["run"] == "r1" and report["test_set"] == "t.geojson"
    agg = report["aggregate"]
    assert agg["weak_labels"]["accuracy"] == 1.0
    assert agg["vs_products"]["products_disagree"]["pixels"] == 0
    assert agg["independent"]["model"]["accuracy"] == 1.0
    assert agg["independent"]["model"]["area_weighted_accuracy"] == 1.0
    assert (run / "evaluation" / "report.md").read_text().startswith("# Evaluation")
