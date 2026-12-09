import numpy as np
import pytest

from landcover_v3 import features as F
from landcover_v3.config import Window


def stack(value=800, quality=0, h=6, w=6, nir=None):
    s = np.full((7, h, w), value, np.int16)
    s[5], s[6] = 1, quality
    if nir is not None:
        s[3] = nir
    return s


def test_cyclic_lag_months_wrap_inside_the_window():
    months = Window(start="2025-12", end="2026-11").months()
    jan = (2026, 1)
    assert F.cyclic_lags(months, jan) == {3: (2026, 10), 6: (2026, 7), 9: (2026, 4)}
    assert F.cyclic_lags(months, (2025, 12)) == {3: (2026, 9), 6: (2026, 6), 9: (2026, 3)}
    assert F.cyclic_lags(months, (2026, 11)) == {3: (2026, 8), 6: (2026, 5), 9: (2026, 2)}


def test_real_lags_go_back_across_the_year_boundary():
    assert F.real_lag_month((2026, 1), 3) == (2025, 10)
    assert F.real_lag_month((2026, 2), 9) == (2025, 5)
    assert F.real_lag_month((2026, 12), 12) == (2025, 12)


def test_seasonal_names_are_single_plus_nine_per_lag_plus_stats_and_deltas():
    single = F.feature_names("single")
    names = F.feature_names("seasonal")
    assert names[:len(single)] == single and len(set(names)) == len(names)
    for k in F.LAGS:
        assert [n for n in names if n.startswith(f"lag{k}_")] == [f"lag{k}_{p}" for p in F.POINT]
    assert len(F.POINT) == 9
    assert len(names) == len(single) + 27 + 8 + 2
    assert "ndvi_delta_lag3" in names and "ndvi_delta_lag6" in names


def seasonal(anchor_nir, lag_nirs):
    names, a = F.single_features(stack(nir=anchor_nir), 1)
    lags = {k: None if v is None else F.lag_point_features(stack(nir=v)) for k, v in lag_nirs.items()}
    return F.seasonal_names(names), F.seasonal_features(a, lags)


def test_missing_lag_is_nan_and_stats_use_the_remaining_months():
    names, x = seasonal(3000, {3: 1000, 6: None, 9: 1000})
    col = {n: x[..., i] for i, n in enumerate(names)}
    assert np.isnan(col["lag6_ndvi"]).all() and np.isnan(col["ndvi_delta_lag6"]).all()
    assert np.isfinite(col["lag3_ndvi"]).all() and np.isfinite(col["ndvi_mean4"]).all()
    expected = np.mean([col["ndvi"][0, 0], col["lag3_ndvi"][0, 0], col["lag9_ndvi"][0, 0]])
    assert col["ndvi_mean4"][0, 0] == pytest.approx(expected, rel=1e-5)
    assert col["ndvi_delta_lag3"][0, 0] == pytest.approx(col["ndvi"][0, 0] - col["lag3_ndvi"][0, 0], rel=1e-5)


def test_invalid_lag_pixels_are_nan():
    lag = stack(quality=2)
    f = F.lag_point_features(lag)
    assert f.shape == (6, 6, 9) and np.isnan(f).all()


def test_dropout_blanks_whole_lags_and_recomputes_derived_columns():
    names, x = seasonal(3000, {3: 1000, 6: 1000, 9: 1000})
    X = x.reshape(-1, x.shape[-1]).repeat(200, axis=0)
    out = F.drop_lags(X, names, 0.15, np.random.default_rng(0))
    assert out is not X and np.isfinite(X).all() is not None
    i = {n: j for j, n in enumerate(names)}
    dropped = np.isnan(out[:, i["lag3_ndvi"]])
    assert 0.08 < dropped.mean() < 0.22
    for p in F.POINT:                                   # all 9 columns of a lag go together
        assert (np.isnan(out[:, i[f"lag3_{p}"]]) == dropped).all()
    assert np.isnan(out[dropped, i["ndvi_delta_lag3"]]).all()
    keep = ~dropped & ~np.isnan(out[:, i["lag6_ndvi"]]) & ~np.isnan(out[:, i["lag9_ndvi"]])
    assert np.allclose(out[keep], X[keep], equal_nan=True)
    again = F.drop_lags(X, names, 0.15, np.random.default_rng(0))
    assert np.array_equal(out, again, equal_nan=True)
    assert np.array_equal(F.drop_lags(X, names, 0.0, np.random.default_rng(0)), X, equal_nan=True)
