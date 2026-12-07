"""Holdout evaluation: confusion -> metrics, per-tile gates, and a full run on the single-mode fixture tile."""
import numpy as np
import pytest

from landcover_v3 import cli, evaluate, sample, train
from landcover_v3.config import Evaluation
from landcover_v3.paths import evaluation_path
from tests.test_single_mode import cfg  # noqa: F401  (fixture)

NAMES = ["water", "agricultural", "building", "other_human_made", "other"]


def conf(**cells):
    c = np.zeros((5, 5), np.int64)
    for k, v in cells.items():
        i, j = (int(x) for x in k[1:].split("_"))     # c1_2 = true 1 predicted 2
        c[i, j] = v
    return c


def test_metrics_from_a_confusion_matrix():
    m = evaluate.class_metrics(conf(c2_2=80, c2_1=20, c1_1=90, c1_2=10, c4_4=50), insufficient=[])
    b = m["building"]
    assert (b["precision"], b["recall"]) == (80 / 90, 0.8)
    assert b["f1"] == pytest.approx(2 * 80 / (2 * 80 + 10 + 20))
    assert m["other_human_made"] == {"precision": None, "recall": None, "f1": None, "support": 0, "status": "absent"}


def test_insufficient_classes_are_reported_as_such_not_as_f1_and_leave_the_macro():
    c = conf(c2_2=100, c1_1=100, c4_4=100, c4_2=100)
    m = evaluate.class_metrics(c, insufficient=["agricultural"])
    assert m["agricultural"] == {"status": "insufficient"}
    full = evaluate.class_metrics(c, insufficient=[])
    assert evaluate.macro_f1(m) == pytest.approx(np.mean([m["building"]["f1"], m["other"]["f1"]]))
    assert evaluate.macro_f1(m) != evaluate.macro_f1(full)


GATES = Evaluation()


def metrics(building_f1, agri_p, macro):
    return {"macro_f1": macro, "classes": {"building": {"f1": building_f1, "status": "ok"},
                                           "agricultural": {"precision": agri_p, "status": "ok", "support": 10}}}


def test_agricultural_never_predicted_fails_the_gate():
    g = evaluate.gates(metrics(0.9, None, 0.9), GATES)
    assert g["agri_precision"]["status"] == "fail" and g["agri_precision"]["value"] == 0.0


def test_gates_pass_and_fail_per_gate():
    g = evaluate.gates(metrics(0.8, 0.75, 0.8), GATES)
    assert {k: v["status"] for k, v in g.items()} == {"macro_f1": "pass", "building_f1": "pass", "agri_precision": "pass"}
    g = evaluate.gates(metrics(0.69, 0.70, 0.74), GATES)
    assert {k: v["status"] for k, v in g.items()} == {"macro_f1": "fail", "building_f1": "fail", "agri_precision": "pass"}


def test_a_gate_on_an_insufficient_class_is_insufficient_not_pass_or_fail():
    m = metrics(0.9, 0.9, 0.9)
    m["classes"]["building"] = {"status": "insufficient"}
    m["classes"]["agricultural"] = {"status": "absent", "precision": None, "support": 0}
    g = evaluate.gates(m, GATES)
    assert g["building_f1"]["status"] == g["agri_precision"]["status"] == "insufficient"
    assert g["macro_f1"]["status"] == "pass"


def test_full_evaluation_scores_every_holdout_month_and_reports_gates(cfg, capsys):  # noqa: F811
    from tests.test_single_mode import write_tile
    write_tile(cfg, "40RCN")
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    rep = evaluate.evaluate_run(cfg, run)
    t = rep["tiles"]["40RCN"]
    assert sorted(t["months"]) == ["2026-01", "2026-02"] and rep["run"] == run.name
    assert t["classes"]["water"]["status"] == "ok" and t["classes"]["other_human_made"]["status"] == "insufficient"
    assert t["confusion"]["classes"] == NAMES and np.array(t["confusion"]["matrix"]).sum() == t["scored_px"]
    # partial row, unlabelled stripe and the month-2 missing anchor are not scored
    assert t["scored_px"] < 2 * 60 * 60 - 2 * (60 + 4 * 50) - 50
    assert t["classes"]["building"]["f1"] > 0.9 and set(t["gates"]) == {"macro_f1", "building_f1", "agri_precision"}
    assert t["gates"]["macro_f1"]["status"] == "pass" and rep["passed"] is True
    assert evaluation_path(run.name, ".json").exists() and evaluation_path(run.name, ".md").exists()
    assert "pass" in evaluate.render_markdown(rep)


def test_cli_evaluate_prints_gates_and_refuses_training_tiles(cfg, tmp_path, capsys):  # noqa: F811
    from tests.test_single_mode import write_tile
    write_tile(cfg, "40RCN")
    cpath = tmp_path / "v3.yaml"
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    code = cli.main(["evaluate", "--mode", "single", "--run", run.name, "-c", str(cpath)])
    out = capsys.readouterr().out
    assert code == (0 if "PASS" in out.splitlines()[-2] else 1) and "macro_f1" in out and "40RCN" in out
    assert cli.main(["evaluate", "--mode", "single", "--run", run.name, "--tile", "36RUV", "-c", str(cpath)]) == 2


def test_a_run_with_a_missing_holdout_month_does_not_pass(cfg):  # noqa: F811
    from landcover_v3.paths import composite_path
    from tests.test_single_mode import write_tile
    write_tile(cfg, "40RCN")
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    composite_path("40RCN", 2026, 2).delete()
    rep = evaluate.evaluate_run(cfg, run)
    assert rep["tiles"]["40RCN"]["missing_months"] == ["2026-02"] and rep["passed"] is False
