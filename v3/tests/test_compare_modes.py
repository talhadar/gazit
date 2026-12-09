"""Side-by-side mode comparison: identical pixels for every mode, and the 'no gain' flag."""
import numpy as np
import pytest

from landcover_v3 import cli, compare_modes as cm, sample, train
from tests.test_single_mode import cfg, write_tile  # noqa: F401  (cfg is a fixture)


def summ(agri_p, macro, status="ok"):
    agri = {"status": status, "precision": agri_p} if status == "ok" else {"status": status}
    return {"classes": {"agricultural": agri}, "macro_f1": macro}


def v(base, mode):
    return cm.verdicts({"single": base, "seasonal": mode})["seasonal"]["status"]


def test_gain_needs_better_agricultural_precision_without_losing_macro_f1():
    assert v(summ(0.80, 0.80), summ(0.85, 0.80)) == "gain"
    assert v(summ(0.80, 0.80), summ(0.85, 0.79)) == "no_gain"      # lost macro-F1
    assert v(summ(0.80, 0.80), summ(0.80, 0.90)) == "no_gain"      # precision not beaten
    assert v(summ(0.80, 0.80), summ(0.70, 0.90)) == "no_gain"


def test_missing_agricultural_precision_or_macro_is_insufficient_not_a_verdict():
    assert v(summ(0.8, 0.8), summ(None, 0.8, status="insufficient")) == "insufficient"
    assert v(summ(0.8, None), summ(0.9, 0.8)) == "insufficient"


@pytest.fixture
def runs(cfg):  # noqa: F811
    write_tile(cfg, "40RCN")
    key = sample.build_samples(cfg).name
    return cfg, {m: train.train_model(cfg, key, m) for m in ("single", "seasonal")}


def test_two_modes_are_scored_on_the_same_pixels_in_one_report(runs):
    cfg, r = runs  # noqa: F811
    rep = cm.compare_modes(cfg, r)
    assert rep["modes"] == ["single", "seasonal"] and rep["runs"] == {m: x.name for m, x in r.items()}
    s = rep["overall"]
    assert s["single"]["scored_px"] == s["seasonal"]["scored_px"] > 0
    assert np.array(s["single"]["confusion"]["matrix"]).sum() == s["single"]["scored_px"]
    assert rep["verdicts"]["seasonal"]["status"] in ("gain", "no_gain", "insufficient")
    assert cm.comparison_path({m: x.name for m, x in r.items()}, ".md").exists()
    assert "seasonal" in cm.comparison_path({m: x.name for m, x in r.items()}, ".md").read_text()


def test_a_pixel_a_mode_cannot_predict_is_dropped_for_every_mode(runs, monkeypatch):
    cfg, r = runs  # noqa: F811
    full = cm.compare_modes(cfg, r)["overall"]["single"]["scored_px"]
    real = cm._v3_prediction

    def blanked(run, mode, tile, y, m):
        p = real(run, mode, tile, y, m).copy()
        if mode == "seasonal":
            p[:10] = 255
        return p
    monkeypatch.setattr(cm, "_v3_prediction", blanked)
    rep = cm.compare_modes(cfg, r)["overall"]
    assert rep["single"]["scored_px"] == rep["seasonal"]["scored_px"] < full


def test_bad_input_is_refused(runs):
    cfg, r = runs  # noqa: F811
    with pytest.raises(ValueError, match="single"):
        cm.compare_modes(cfg, {"seasonal": r["seasonal"]})
    with pytest.raises(ValueError, match="holdout"):
        cm.compare_modes(cfg, r, tiles=["36RUV"])


def test_cli_compares_modes_and_needs_a_single_run(runs, tmp_path, capsys):
    cfg, r = runs  # noqa: F811
    c = str(tmp_path / "v3.yaml")
    assert cli.main(["compare-modes", "-c", c, "--single-run", r["single"].name, "--seasonal-run", r["seasonal"].name]) == 0
    out = capsys.readouterr().out
    assert "seasonal:" in out and "report:" in out
    with pytest.raises(SystemExit):
        cli.main(["compare-modes", "-c", c, "--seasonal-run", r["seasonal"].name])
