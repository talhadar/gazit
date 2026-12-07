import numpy as np
import pytest

from landcover_v3 import features as F


def stack(h=40, w=40, quality=0, value=800):
    s = np.full((7, h, w), value, np.int16)
    s[5] = 1
    s[6] = quality
    return s


def test_names_match_columns_and_are_unique():
    names, x = F.single_features(stack(), month=3)
    assert x.shape == (40, 40, len(names)) and len(set(names)) == len(names)
    assert F.feature_names("single") == names


def test_groups_present():
    names = F.feature_names("single")
    for prefix in ("B02", "ndvi", "mndwi", "ndbi", "sp_", "month_sin", "month_cos", "tex_", "edge_"):
        assert any(n.startswith(prefix) for n in names), prefix


def test_month_encoding_is_cyclic():
    n = F.feature_names("single")
    i, j = n.index("month_sin"), n.index("month_cos")
    _, x = F.single_features(stack(), month=1)
    _, y = F.single_features(stack(), month=7)
    assert x[0, 0, i] == pytest.approx(-y[0, 0, i], abs=1e-5) and x[0, 0, j] == pytest.approx(-y[0, 0, j], abs=1e-5)


def test_invalid_anchor_pixel_is_nan_in_band_features():
    s = stack()
    s[6, 5, 5] = 2
    names, x = F.single_features(s, month=1)
    assert np.isnan(x[5, 5, names.index("B04")]) and not np.isnan(x[6, 6, names.index("B04")])


def test_edge_feature_fires_on_a_step_and_texture_on_noise():
    s = stack()
    s[3, :, 20:] = 3000  # NIR step
    names, x = F.single_features(s, month=1)
    edge = x[..., names.index("edge_B08")]
    assert edge[20, 19:21].min() > 0 and edge[20, 5] == 0
    flat = x[..., names.index("tex_B08_std3")]
    assert flat[20, 5] == 0 and flat[20, 20] > 0


def test_interior_of_a_window_with_halo_equals_the_whole_tile():
    rng = np.random.default_rng(0)
    s = rng.integers(100, 3000, (7, 80, 80)).astype(np.int16)
    s[6] = 0
    _, full = F.single_features(s, month=4)
    h = F.HALO
    _, win = F.single_features(s[:, 20 - h:50 + h, 20 - h:50 + h], month=4)
    assert np.allclose(full[20:50, 20:50], win[h:-h, h:-h], equal_nan=True)
