import numpy as np
import pytest

from landcover.features import (
    EDGE_WINDOWS,
    FEATURE_NAMES,
    HALO,
    WINDOWS,
    compute_features,
    to_storage,
)
from landcover.imagery import Scene


def _scene(blue, green, red, nir, valid=None):
    reflectance = np.array([[[blue]], [[green]], [[red]], [[nir]]], dtype=np.float32)
    if valid is None:
        valid = np.ones((1, 1), dtype=bool)
    return Scene(reflectance=reflectance, valid=valid)


def _feature(features, name):
    return features[FEATURE_NAMES.index(name), 0, 0]


def test_feature_values_on_synthetic_vegetation():
    features = compute_features(_scene(blue=0.04, green=0.08, red=0.05, nir=0.35))
    assert features.shape == (len(FEATURE_NAMES), 1, 1)
    assert features.dtype == np.float32
    assert _feature(features, "b08") == pytest.approx(0.35)
    assert _feature(features, "ndvi") == pytest.approx(0.30 / 0.40)
    assert _feature(features, "ndwi") == pytest.approx(-0.27 / 0.43)
    assert _feature(features, "brightness") == pytest.approx(0.13)
    assert _feature(features, "ratio_b04_b03") == pytest.approx(0.625)
    assert _feature(features, "ratio_b02_b04") == pytest.approx(0.8)
    assert _feature(features, "ratio_b03_b02") == pytest.approx(2.0)


def test_water_has_positive_ndwi_and_negative_ndvi():
    features = compute_features(_scene(blue=0.06, green=0.05, red=0.03, nir=0.01))
    assert _feature(features, "ndwi") > 0.5
    assert _feature(features, "ndvi") < 0


def test_zero_denominator_gives_nan_not_inf():
    features = compute_features(_scene(0.0, 0.0, 0.0, 0.0))
    assert np.isnan(_feature(features, "ndvi"))
    assert np.isnan(_feature(features, "ratio_b04_b03"))
    assert not np.isinf(features).any()


def test_invalid_pixels_have_nan_features():
    features = compute_features(_scene(0.04, 0.08, 0.05, 0.35, valid=np.zeros((1, 1), bool)))
    assert np.isnan(features).all()



def _uniform_scene(height, width, values=(0.10, 0.12, 0.15, 0.20)):
    reflectance = np.empty((4, height, width), dtype=np.float32)
    for b, v in enumerate(values):
        reflectance[b] = v
    return Scene(reflectance=reflectance, valid=np.ones((height, width), dtype=bool))


def _layers(features, prefix):
    return [i for i, name in enumerate(FEATURE_NAMES) if name.startswith(prefix)]


def test_halo_equals_largest_window_radius():
    assert HALO == max(WINDOWS) // 2 == 15
    # The gradient needs one extra pixel; texture windows must still fit inside the halo.
    assert max(EDGE_WINDOWS) // 2 + 1 <= HALO


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_masked_region_does_not_leak_into_valid_neighbours():
    # Uniform land with a cloud block whose (masked) DNs would be extremely bright.
    scene = _uniform_scene(64, 64)
    reference = compute_features(_uniform_scene(64, 64))
    scene.reflectance[:, 20:40, 20:40] = 1.5
    scene.valid[20:40, 20:40] = False
    scene.reflectance[:, ~scene.valid] = np.nan
    # ...and an outside-swath strip of all-zero DNs.
    scene.valid[:, :5] = False
    scene.reflectance[:, :, :5] = np.nan

    features = compute_features(scene)
    valid = scene.valid
    assert np.isnan(features[:, ~valid]).all()
    # Valid pixels right next to the masked areas look exactly like untouched land.
    for i, name in enumerate(FEATURE_NAMES):
        if name.startswith(("grad_", "edge_density")):
            continue
        np.testing.assert_allclose(
            features[i][valid], reference[i][valid], atol=1e-5, err_msg=name
        )
    for i in _layers(features, "brightness_std") + _layers(features, "brightness_range"):
        assert np.nanmax(features[i][valid]) < 1e-5, FEATURE_NAMES[i]


def test_texture_ignores_mask_boundaries():
    # The step from land to masked pixels must not register as an edge.
    scene = _uniform_scene(64, 64)
    scene.valid[:, 32:] = False
    scene.reflectance[:, :, 32:] = np.nan
    features = compute_features(scene)
    for i in _layers(features, "grad_") + _layers(features, "edge_density"):
        layer = features[i][scene.valid]
        finite = layer[np.isfinite(layer)]
        assert finite.size and np.abs(finite).max() < 1e-6, FEATURE_NAMES[i]


def test_gradient_is_nan_next_to_masked_pixels():
    scene = _uniform_scene(16, 16)
    scene.valid[8, 8] = False
    scene.reflectance[:, 8, 8] = np.nan
    grad = compute_features(scene)[FEATURE_NAMES.index("grad_brightness")]
    assert np.isnan(grad[7:10, 7:10]).all()
    assert np.isfinite(grad[3, 3])


def _grid_scene(size=64, period=4):
    """Bright 1-pixel lines every `period` pixels on dark ground, like a street grid."""
    scene = _uniform_scene(size, size, values=(0.08, 0.09, 0.10, 0.12))
    lines = np.zeros((size, size), dtype=bool)
    lines[::period, :] = True
    lines[:, ::period] = True
    scene.reflectance[:, lines] = np.array([0.30, 0.32, 0.34, 0.36], dtype=np.float32)[:, None]
    return scene


def test_texture_and_edges_respond_to_grid_and_stay_low_on_flat():
    flat = compute_features(_uniform_scene(64, 64))
    grid = compute_features(_grid_scene())
    centre = (slice(16, 48), slice(16, 48))
    for w in EDGE_WINDOWS:
        density = FEATURE_NAMES.index(f"edge_density{w}")
        grad_mean = FEATURE_NAMES.index(f"grad_mean{w}")
        assert np.nanmax(flat[density][centre]) == 0
        assert np.nanmax(flat[grad_mean][centre]) < 1e-6
        assert np.nanmin(grid[density][centre]) > 0.5
        assert np.nanmin(grid[grad_mean][centre]) > 0.05
    for w in WINDOWS:
        std = FEATURE_NAMES.index(f"brightness_std{w}")
        assert np.nanmax(flat[std][centre]) < 1e-6
        # A 3x3 window can fall between lines 4 px apart; wider ones always span one.
        if w > 3:
            assert np.nanmin(grid[std][centre]) > 0.05


def test_neighbourhood_stats_on_a_known_window():
    scene = _uniform_scene(9, 9)
    scene.reflectance[:, 4, 4] = 0.5  # one bright pixel in the centre
    features = compute_features(scene)
    brightness = np.array([0.1425] * 8 + [0.5])
    for stat, expected in {
        "mean": brightness.mean(),
        "std": brightness.std(),
        "range": brightness.max() - brightness.min(),
    }.items():
        value = features[FEATURE_NAMES.index(f"brightness_{stat}3"), 4, 4]
        assert value == pytest.approx(expected, abs=1e-5), stat


def test_window_partly_outside_image_uses_only_inside_pixels():
    scene = _uniform_scene(8, 8)
    features = compute_features(scene)
    corner_mean = features[FEATURE_NAMES.index("brightness_mean31"), 0, 0]
    assert corner_mean == pytest.approx(0.1425, abs=1e-6)


def test_to_storage_is_float16_and_keeps_nan():
    stored = to_storage(np.array([0.123456, np.nan, 1e9, -1e9], dtype=np.float32))
    assert stored.dtype == np.float16
    assert np.isnan(stored[1])
    assert np.isfinite(stored[[0, 2, 3]]).all()
    assert stored[0] == pytest.approx(0.123456, rel=1e-3)
