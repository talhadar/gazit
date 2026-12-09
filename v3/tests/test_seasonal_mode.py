"""seasonal mode end to end on the single-mode fixture tile: same rows, cyclic training lags, dropout, real-date lags."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio

from landcover_v3 import cli, features as F, predict, sample, train
from landcover_v3.paths import composite_path, prediction_meta_path, prediction_path
from tests.conftest import local
from tests.test_single_mode import N, cfg, rows  # noqa: F401  (cfg is a fixture)


def table(folder, name):
    with (folder / name).read() as p:
        return pq.read_table(p).to_pydict()


def test_seasonal_uses_the_same_rows_and_extends_the_single_features(cfg):  # noqa: F811
    folder = sample.build_samples(cfg)
    m = (folder / "manifest.json").read_json()
    single, seasonal = table(folder, "single.parquet"), table(folder, "seasonal.parquet")
    assert list(seasonal) == F.feature_names("seasonal") == m["features"]["seasonal"]
    assert len(seasonal["ndvi"]) == m["n_rows"] == len(rows(folder)["label"])
    for n in F.feature_names("single"):
        assert np.array_equal(single[n], seasonal[n], equal_nan=True)


def test_training_lags_wrap_inside_the_window_and_missing_pixels_are_nan(cfg):  # noqa: F811
    folder = sample.build_samples(cfg)
    r, s = rows(folder), table(folder, "seasonal.parquet")
    month = np.array(r["month"])
    ndvi, lag3, lag6 = (np.array(s[n]) for n in ("ndvi", "lag3_ndvi", "lag6_ndvi"))
    jan = month == 1
    # two-month window: lag 6 wraps to the anchor's own month, lag 3 to the other month (anchor missing at rows<5, cols 20-29 in Feb)
    assert np.allclose(lag6[jan], ndvi[jan], equal_nan=True)
    gap = np.array([(rr < 5 and 20 <= cc < 30) for rr, cc in zip(r["row"], r["col"])])
    assert np.isnan(lag3[jan & gap]).all() and jan.any() and (jan & gap).any()
    assert np.isfinite(lag3[jan & ~gap]).all()


def test_train_applies_and_records_the_lag_dropout(cfg):  # noqa: F811
    key = sample.build_samples(cfg).name
    run = train.train_model(cfg, key, "seasonal")
    m = (run / "manifest.json").read_json()
    assert m["mode"] == "seasonal" and m["lag_dropout"] == cfg.model.lag_dropout == 0.12
    assert m["features"] == F.feature_names("seasonal")
    single = train.train_model(cfg, key, "single")
    assert (single / "manifest.json").read_json()["lag_dropout"] is None
    off = cfg.model_copy(update={"model": cfg.model.model_copy(update={"lag_dropout": 0.0})})
    other = train.train_model(off, key, "seasonal")
    assert (other / "manifest.json").read_json()["lag_dropout"] in (None, 0.0)


def test_lag_dropout_is_validated(cfg):  # noqa: F811
    from landcover_v3.config import Model
    for bad in (1.0, -0.1):
        with pytest.raises(ValueError, match="lag_dropout"):
            Model(lag_dropout=bad)


def copy_composite(src, dst):
    with composite_path("36RUV", *src).read() as a, open(a, "rb") as f, composite_path("36RUV", *dst).write() as b:
        open(b, "wb").write(f.read())


def test_predict_uses_real_lags_with_fallback_and_records_the_months(cfg):  # noqa: F811
    run = train.train_model(cfg, sample.build_samples(cfg).name, "seasonal")
    copy_composite((2026, 1), (2025, 12))      # M-3 of 2026-03 would be 2025-12; here for 2026-02 it is the +1 fallback of 2025-11
    copy_composite((2026, 1), (2025, 8))       # M-6 of 2026-02 exactly
    out = predict.predict_tile_month(run, "36RUV", 2026, 2, "seasonal")
    meta = json.loads(prediction_meta_path(run.name, "36RUV", 2026, 2).read_text())
    assert meta["lags"] == {"M-3": {"wanted": "2025-11", "used": "2025-12"},
                            "M-6": {"wanted": "2025-08", "used": "2025-08"},
                            "M-9": {"wanted": "2025-05", "used": None}}
    with rasterio.open(local(out)) as ds:
        pred = ds.read(1)
        assert ds.tags()["lags"] == "3:2025-12,6:2025-08,9:None" and ds.tags()["mode"] == "seasonal"
    assert (pred[0:5, 20:30] == 255).all() and (pred[10:, :] != 255).all()
    assert (pred[:, :10] == 0).mean() > 0.9


def test_predict_refuses_a_mode_mismatch(cfg):  # noqa: F811
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    with pytest.raises(ValueError, match="not 'seasonal'"):
        predict.predict_tile_month(run, "36RUV", 2026, 1, "seasonal")


def test_cli_train_and_predict_seasonal(cfg, tmp_path, capsys):  # noqa: F811
    c = str(tmp_path / "v3.yaml")
    assert cli.main(["train", "--mode", "seasonal", "-c", c]) == 0
    run = capsys.readouterr().out.split("run ")[-1].strip()
    assert cli.main(["predict", "--mode", "seasonal", "--run", run, "--tile", "36RUV", "--month", "2026-01",
                     "-c", c]) == 0
    assert prediction_path(run, "36RUV", 2026, 1).exists() and prediction_meta_path(run, "36RUV", 2026, 1).exists()


@pytest.mark.parametrize("workers", [1, 2])
def test_backfill_adds_the_other_modes_to_a_single_only_set_without_a_redraw(cfg, workers):  # noqa: F811
    folder = sample.build_samples(cfg)
    full = {n: table(folder, f"{n}.parquet") for n in ("seasonal", "yearly")}
    rows_before = rows(folder)
    m = (folder / "manifest.json").read_json()
    for n in ("seasonal", "yearly"):                       # make it look like an old single-only set
        (folder / f"{n}.parquet").delete()
    m["features"] = ["single"]
    (folder / "manifest.json").write_json(m, indent=2)
    out = sample.backfill_modes(cfg, folder.name, workers=workers)
    m2 = (out / "manifest.json").read_json()
    assert set(m2["features"]) == {"single", "seasonal", "yearly"} and m2["backfilled"]["modes"] == ["seasonal", "yearly"]
    assert rows(out) == rows_before
    for n in ("seasonal", "yearly"):
        got = table(out, f"{n}.parquet")
        assert list(got) == list(full[n])
        for c in got:
            assert np.allclose(got[c], full[n][c], equal_nan=True)
    assert sample.backfill_modes(cfg, folder.name) == out  # nothing missing: a no-op
    X, y, _ = train.load_samples(folder.name, "yearly")      # the loader accepts the backfilled manifest
    assert X.shape == (len(y), len(F.feature_names("yearly")))
