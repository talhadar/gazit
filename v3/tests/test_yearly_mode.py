"""yearly mode end to end on the single-mode fixture tile (two-month window, so min_valid_months is lowered)."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio

from landcover_v3 import cli, features as F, predict, sample, train
from landcover_v3.config import Model
from landcover_v3.paths import composite_path, prediction_meta_path, prediction_path
from tests.conftest import local
from tests.test_single_mode import N, cfg, rows  # noqa: F401  (cfg is a fixture)
from tests.test_seasonal_mode import copy_composite, table


@pytest.fixture
def ycfg(cfg):  # noqa: F811
    return cfg.model_copy(update={"model": cfg.model.model_copy(update={"min_valid_months": 2})})


def test_min_valid_months_is_validated():
    assert Model().min_valid_months == 6
    for bad in (0, 13):
        with pytest.raises(ValueError, match="min_valid_months"):
            Model(min_valid_months=bad)


def test_yearly_uses_the_same_rows_and_extends_the_single_features(cfg):  # noqa: F811
    folder = sample.build_samples(cfg)
    m = (folder / "manifest.json").read_json()
    single, yearly = table(folder, "single.parquet"), table(folder, "yearly.parquet")
    assert list(yearly) == F.feature_names("yearly") == m["features"]["yearly"]
    assert len(yearly["ndvi_mean12"]) == m["n_rows"] == len(rows(folder)["label"])
    for n in F.feature_names("single"):
        assert np.array_equal(single[n], yearly[n], equal_nan=True)
    r = rows(folder)
    month = np.array(r["month"])
    gap = np.array([(rr < 5 and 20 <= cc < 30) for rr, cc in zip(r["row"], r["col"])])
    nv = np.array(yearly["n_valid12"])
    assert (nv[(month == 1) & ~gap] == 2).all() and (nv[(month == 1) & gap] == 1).all()


def test_train_drops_rows_below_the_minimum_and_records_it(ycfg):
    key = sample.build_samples(ycfg).name
    run = train.train_model(ycfg, key, "yearly")
    m = (run / "manifest.json").read_json()
    assert m["mode"] == "yearly" and m["min_valid_months"] == 2 and m["features"] == F.feature_names("yearly")
    n_all = (sample.sample_dir(key) / "manifest.json").read_json()["n_rows"]
    assert 0 < m["n_train_rows"] < n_all
    assert (train.train_model(ycfg, key, "single") / "manifest.json").read_json()["min_valid_months"] is None


def test_predict_records_the_months_used_and_blanks_a_missing_anchor(ycfg):
    run = train.train_model(ycfg, sample.build_samples(ycfg).name, "yearly")
    copy_composite((2026, 1), (2025, 12))
    out = predict.predict_tile_month(run, "36RUV", 2026, 2, "yearly")
    meta = json.loads(prediction_meta_path(run.name, "36RUV", 2026, 2).read_text())
    assert meta["months_used"] == ["2025-12", "2026-01", "2026-02"] and len(meta["months_missing"]) == 9
    assert meta["min_valid_months"] == 2
    with rasterio.open(local(out)) as ds:
        pred = ds.read(1)
        assert ds.tags()["mode"] == "yearly" and ds.tags()["months_used"] == "2025-12,2026-01,2026-02"
    assert (pred[0:5, 20:30] == 255).all()              # anchor missing there
    assert (pred[10:, :] != 255).all() and (pred[:, :10] == 0).mean() > 0.9


def test_predict_is_nodata_where_fewer_than_the_minimum_months_are_valid(ycfg):
    run = train.train_model(ycfg, sample.build_samples(ycfg).name, "yearly")
    out = predict.predict_tile_month(run, "36RUV", 2026, 1, "yearly")     # M-11..M holds only 2026-01: 1 < 2
    with rasterio.open(local(out)) as ds:
        assert (ds.read(1) == 255).all()
    out = predict.predict_tile_month(run, "36RUV", 2026, 2, "yearly")     # 2026-01 and 2026-02: 2 months
    with rasterio.open(local(out)) as ds:
        pred = ds.read(1)
    assert (pred[10:, :] != 255).all() and (pred[0:5, 20:30] == 255).all()


def test_cli_train_and_predict_yearly(ycfg, tmp_path, capsys):
    import yaml
    c = tmp_path / "v3.yaml"
    raw = yaml.safe_load(c.read_text())
    raw["model"]["min_valid_months"] = 2
    c.write_text(yaml.safe_dump(raw))
    assert cli.main(["train", "--mode", "yearly", "-c", str(c)]) == 0
    run = capsys.readouterr().out.split("run ")[-1].strip()
    assert cli.main(["predict", "--mode", "yearly", "--run", run, "--tile", "36RUV", "--month", "2026-01",
                     "-c", str(c)]) == 0
    assert prediction_path(run, "36RUV", 2026, 1).exists() and prediction_meta_path(run, "36RUV", 2026, 1).exists()
