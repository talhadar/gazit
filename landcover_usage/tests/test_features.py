import numpy as np
import pytest

from landcover.features import GROUPS, compute_features, feature_names, required_halo

ALL = ["monthly_indices", "temporal_stats", "ndvi_seasonality", "valid_count"]


def make(b02=500, b03=600, b04=700, b08=2800, b11=1500, shape=(2, 2)):
    s = np.zeros((12, 7, *shape), np.int16)
    for i, v in enumerate((b02, b03, b04, b08, b11)):
        s[:, i] = v
    return s


def col(names, feats, n):
    return feats[..., names.index(n)]


def test_feature_count_and_stable_order():
    n1, f = compute_features(make(), ALL)
    n2, _ = compute_features(make(), ALL)
    assert n1 == n2 == feature_names(ALL)
    assert len(set(n1)) == len(n1) == f.shape[-1]
    assert 70 <= len(n1) <= 95
    assert f.dtype == np.float32 and f.shape[:2] == (2, 2)


def test_index_formulas():
    n, f = compute_features(make(), ALL)
    assert col(n, f, "ndvi_median")[0, 0] == pytest.approx((2800 - 700) / (2800 + 700))
    assert col(n, f, "ndwi_median")[0, 0] == pytest.approx((600 - 2800) / (600 + 2800))
    assert col(n, f, "mndwi_median")[0, 0] == pytest.approx((600 - 1500) / (600 + 1500))
    assert col(n, f, "ndbi_median")[0, 0] == pytest.approx((1500 - 2800) / (1500 + 2800))


def test_stats_match_numpy_and_order_invariant():
    rng = np.random.default_rng(0)
    s = make(shape=(3, 3))
    s[:, 3] = rng.integers(1000, 4000, (12, 3, 3))
    n, f = compute_features(s, ALL)
    x = s[:, 3].astype(float)
    for stat, fn in [("min", np.min), ("max", np.max), ("median", np.median),
                     ("p10", lambda a, axis: np.percentile(a, 10, axis=axis)),
                     ("p90", lambda a, axis: np.percentile(a, 90, axis=axis)),
                     ("p25", lambda a, axis: np.percentile(a, 25, axis=axis)),
                     ("p75", lambda a, axis: np.percentile(a, 75, axis=axis)),
                     ("std", np.std)]:
        np.testing.assert_allclose(col(n, f, f"B08_{stat}"), fn(x, axis=0), rtol=1e-4)
    perm = rng.permutation(12)
    n2, f2 = compute_features(s[perm], ALL)
    for name in n:
        if name in ("ndvi_max_month",) or name.startswith("ndvi_") and name.split("_")[1] in ("djf", "mam", "jja", "son"):
            continue
        np.testing.assert_allclose(col(n2, f2, name), col(n, f, name), rtol=1e-4, equal_nan=True)


def test_invalid_months_excluded_and_nan_when_none():
    s = make(shape=(1, 2))
    s[:, 3, 0, 0] = 1000
    s[:6, 6, 0, 0] = 2  # half the months nodata at pixel (0,0)
    s[:6, 3, 0, 0] = 0
    s[:, 6, 0, 1] = 2  # all invalid at pixel (0,1)
    n, f = compute_features(s, ALL)
    assert col(n, f, "valid_months")[0, 0] == 6
    assert col(n, f, "B08_min")[0, 0] == 1000
    assert col(n, f, "valid_months")[0, 1] == 0
    assert np.isnan(f[0, 1]).sum() == f.shape[-1] - 1  # everything but the count
    nan_names = {n[i] for i in np.where(np.isnan(f[0, 0]))[0]}
    assert nan_names == {"ndvi_mam"}  # months 3-5 all invalid there


def test_fallback_quality_counts_valid():
    s = make(shape=(1, 1))
    s[:, 6] = 1
    n, f = compute_features(s, ALL)
    assert col(n, f, "valid_months")[0, 0] == 12


def test_seasonality():
    s = make(shape=(1, 1))
    ndvi = np.linspace(0.1, 0.8, 12)
    s[:, 2] = 1000
    s[:, 3] = (1000 * (1 + ndvi) / (1 - ndvi)).astype(np.int16)[:, None, None]
    n, f = compute_features(s, ALL)
    nd = (s[:, 3, 0, 0] - 1000) / (s[:, 3, 0, 0] + 1000.0)
    assert col(n, f, "ndvi_max_month")[0, 0] == 12
    assert col(n, f, "ndvi_amplitude")[0, 0] == pytest.approx(np.percentile(nd, 90) - np.percentile(nd, 10), rel=1e-3)
    assert col(n, f, "ndvi_djf")[0, 0] == pytest.approx(nd[[11, 0, 1]].mean(), rel=1e-4)
    assert col(n, f, "ndvi_jja")[0, 0] == pytest.approx(nd[5:8].mean(), rel=1e-4)


def test_groups_selectable():
    assert feature_names(["valid_count"]) == ["valid_months"]
    no_idx = feature_names(["temporal_stats"])
    assert len(no_idx) == 5 * 8
    assert len(feature_names(["monthly_indices", "temporal_stats"])) == 9 * 8
    with pytest.raises(ValueError):
        feature_names(["nope"])


def test_halo_and_shape_checks():
    assert required_halo(ALL) == 0
    assert all(GROUPS[g].halo == 0 for g in ALL)
    assert required_halo([*ALL, "spatial_context"]) == GROUPS["spatial_context"].halo == 15
    with pytest.raises(ValueError):
        compute_features(np.zeros((11, 7, 2, 2), np.int16), ALL)


def test_pixel_vector_shape():
    n, f = compute_features(make(shape=(5,)), ALL)
    assert f.shape == (5, len(n))


def test_spatial_context_crop_invariance():
    """A crop padded by the halo gives the same features as the full window (predict/sample rely on it)."""
    rng = np.random.default_rng(0)
    stack = make(shape=(80, 80)) + rng.integers(0, 300, (12, 7, 80, 80)).astype(np.int16)
    stack[:, 6] = 0
    groups = [*ALL, "spatial_context"]
    halo = required_halo(groups)
    names, full = compute_features(stack, groups)
    assert names == feature_names(groups) and len(names) == 107
    _, part = compute_features(stack[:, :, 10:70, 10:70], groups)
    np.testing.assert_allclose(part[halo:-halo, halo:-halo], full[10 + halo:70 - halo, 10 + halo:70 - halo],
                               rtol=1e-4, atol=1e-5, equal_nan=True)


def test_spatial_context_separates_texture():
    flat = make(shape=(40, 40))
    flat[:, 6] = 0
    busy = flat.copy()
    busy[:, 4, ::2, ::2] = 4000  # checkerboard-ish SWIR
    n, f1 = compute_features(flat, [*ALL, "spatial_context"])
    _, f2 = compute_features(busy, [*ALL, "spatial_context"])
    k = n.index("sp_ndbi_median_std11")
    assert f1[20, 20, k] < 1e-3 < f2[20, 20, k]
