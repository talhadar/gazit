import numpy as np
import pytest

from landcover_v3 import features as F
from landcover_v3.config import Window


def stack(nir, quality=0, h=3, w=3):
    s = np.full((7, h, w), 800, np.int16)
    s[3], s[5], s[6] = nir, 1, quality
    return s


def series(nirs, quality=None):
    """(T, h, w, 4) series features from one composite per month (None = composite missing)."""
    out = [F.series_features(None if n is None else stack(n, 0 if quality is None else quality.get(i, 0)), (3, 3))
           for i, n in enumerate(nirs)]
    return np.stack(out)


def run(nirs, months=None, quality=None):
    months = months or list(range(1, len(nirs) + 1))
    _, a = F.single_features(stack(nirs[-1]), months[-1])
    names = F.yearly_names(F.feature_names("single"))
    x = F.yearly_features(a, series(nirs, quality), months)
    return {n: x[..., i] for i, n in enumerate(names)}, x


def test_cyclic_year_ends_at_the_anchor_and_wraps_inside_the_window():
    months = Window(start="2025-12", end="2026-11").months()
    got = F.cyclic_year(months, (2026, 1))
    assert len(got) == 12 and got[-1] == (2026, 1)
    assert got == [months[(1 - k) % 12] for k in range(11, -1, -1)]
    assert sorted(got) == months                                  # every window month exactly once
    short = Window(start="2026-01", end="2026-02").months()
    assert F.cyclic_year(short, (2026, 1)) == [(2026, 2), (2026, 1)]


def test_real_year_is_m_minus_11_to_m():
    assert F.real_year((2026, 2)) == [(2025, m) for m in range(3, 13)] + [(2026, 1), (2026, 2)]


def test_names_are_single_plus_yearly_columns():
    single = F.feature_names("single")
    names = F.feature_names("yearly")
    assert names[:len(single)] == single and len(set(names)) == len(names)
    assert {"n_valid12", "ndvi_amp12", "ndvi_peak_month", "ndvi_h1_amp", "ndvi_mean12", "mndwi_max12"} <= set(names)


def test_stats_amplitude_and_peak_month_over_twelve_months():
    nirs = [1000] * 12
    nirs[6] = 4000                                               # July peak
    col, _ = run(nirs)
    ndvi = series(nirs)[..., 0]
    assert col["n_valid12"][0, 0] == 12
    assert col["ndvi_peak_month"][0, 0] == 7
    assert col["ndvi_max12"][0, 0] == pytest.approx(ndvi[6, 0, 0], rel=1e-5)
    assert col["ndvi_amp12"][0, 0] == pytest.approx(ndvi[6, 0, 0] - ndvi[0, 0, 0], rel=1e-5)
    assert col["ndvi_mean12"][0, 0] == pytest.approx(ndvi[:, 0, 0].mean(), rel=1e-5)


def test_harmonic_fit_recovers_a_seasonal_cycle():
    t = np.arange(1, 13)
    target = 0.4 + 0.3 * np.cos(2 * np.pi * (t - 5) / 12)         # NDVI peaking in May
    nirs = [int(800 * (1 + v) / (1 - v)) for v in target]         # ndvi = (nir - 800)/(nir + 800) = v
    col, _ = run(nirs)
    assert col["ndvi_h1_amp"][0, 0] == pytest.approx(0.3, abs=0.01)
    assert col["ndvi_peak_month"][0, 0] == 5
    # the phase columns are the harmonic's cos / sin coefficients
    assert np.arctan2(col["ndvi_h1_sin"][0, 0], col["ndvi_h1_cos"][0, 0]) == pytest.approx(2 * np.pi * 5 / 12, abs=0.05)


def test_harmonic_uses_the_calendar_months_not_the_position():
    t = np.array([11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])         # a window that starts in November
    target = 0.4 + 0.3 * np.cos(2 * np.pi * (t - 5) / 12)
    nirs = [int(800 * (1 + v) / (1 - v)) for v in target]
    col, _ = run(nirs, months=list(t))
    assert col["ndvi_peak_month"][0, 0] == 5 and col["ndvi_h1_amp"][0, 0] == pytest.approx(0.3, abs=0.01)


def test_minimum_valid_months_rule():
    nirs = [1000 + 100 * i for i in range(12)]
    quality = {i: 2 for i in range(6)}                            # 6 invalid months -> exactly 6 valid
    col, x = run(nirs, quality=quality)
    assert col["n_valid12"][0, 0] == 6
    assert F.enough_months(x, F.feature_names("yearly"), 6).all()
    quality = {i: 2 for i in range(7)}                            # 5 valid
    col, x = run(nirs, quality=quality)
    assert col["n_valid12"][0, 0] == 5
    assert not F.enough_months(x, F.feature_names("yearly"), 6).any()
    assert np.isfinite(col["ndvi_mean12"][0, 0])                  # still computed from the 5 months


def test_missing_composites_count_as_invalid():
    nirs = [1000] * 12
    nirs[0] = nirs[1] = None
    col, _ = run(nirs)
    assert col["n_valid12"][0, 0] == 10


def test_all_months_invalid_gives_nan_and_zero_count():
    col, _ = run([1000] * 12, quality={i: 2 for i in range(12)})
    assert col["n_valid12"][0, 0] == 0 and np.isnan(col["ndvi_mean12"][0, 0]) and np.isnan(col["ndvi_h1_amp"][0, 0])
