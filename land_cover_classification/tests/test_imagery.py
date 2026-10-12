import numpy as np
import pytest

from conftest import write_user_tif
from landcover.imagery import (
    baseline_from_item_properties,
    needs_offset,
    normalize,
    parse_baseline_from_name,
    read_user_tif,
)

N0512_NAME = "S2C_MSIL2A_20260802T081611_N0512_R121_T36RXV_20260802T135020.tif"
N0300_NAME = "S2B_MSIL2A_20210319T082639_N0300_R021_T36RUU_20210319T221500.tif"


def test_parse_baseline_from_name():
    assert parse_baseline_from_name(N0512_NAME) == pytest.approx(5.12)
    assert parse_baseline_from_name(N0300_NAME) == pytest.approx(3.00)
    assert parse_baseline_from_name("some/dir/" + N0512_NAME) == pytest.approx(5.12)


def test_parse_baseline_missing_raises():
    with pytest.raises(ValueError, match="N0xxx"):
        parse_baseline_from_name("my_renamed_tile.tif")


@pytest.mark.parametrize(
    "baseline, expected",
    [(2.12, False), (3.99, False), (4.0, True), (5.12, True)],
)
def test_needs_offset(baseline, expected):
    assert needs_offset(baseline) is expected


def test_baseline_from_planetary_computer_item_metadata():
    # Planetary Computer scenes carry the baseline as a string property.
    assert not needs_offset(baseline_from_item_properties({"s2:processing_baseline": "02.12"}))
    assert needs_offset(baseline_from_item_properties({"s2:processing_baseline": "05.00"}))


def _dn(value, shape=(2, 2)):
    return np.full((4, *shape), value, dtype=np.uint16)


def test_normalize_applies_offset(invalid_scl):
    scl = np.full((2, 2), 4, dtype=np.uint8)
    with_offset = normalize(_dn(1500), scl, apply_offset=True, invalid_scl=invalid_scl)
    without = normalize(_dn(1500), scl, apply_offset=False, invalid_scl=invalid_scl)
    np.testing.assert_allclose(with_offset.reflectance, 0.05)
    np.testing.assert_allclose(without.reflectance, 0.15)
    assert with_offset.reflectance.dtype == np.float32


@pytest.mark.parametrize("scl_value", [0, 1, 3, 8, 9, 10])
def test_masked_scl_values_are_invalid(scl_value, invalid_scl):
    scl = np.full((2, 2), 4, dtype=np.uint8)
    scl[0, 0] = scl_value
    scene = normalize(_dn(1500), scl, apply_offset=False, invalid_scl=invalid_scl)
    assert not scene.valid[0, 0]
    assert scene.valid.sum() == 3
    assert np.isnan(scene.reflectance[:, 0, 0]).all()


@pytest.mark.parametrize("scl_value", [2, 4, 5, 6, 7, 11])
def test_other_scl_values_stay_valid(scl_value, invalid_scl):
    # Includes snow (11), which is classified rather than masked.
    scl = np.full((2, 2), scl_value, dtype=np.uint8)
    assert normalize(_dn(1500), scl, False, invalid_scl).valid.all()


def test_all_zero_bands_are_invalid(invalid_scl):
    dn = _dn(1500)
    dn[:, 1, 1] = 0
    scl = np.full((2, 2), 4, dtype=np.uint8)  # SCL claims vegetation, bands are empty
    scene = normalize(dn, scl, apply_offset=True, invalid_scl=invalid_scl)
    assert not scene.valid[1, 1]
    assert scene.valid.sum() == 3


def test_read_user_tif_uses_baseline_from_file_name(tmp_path, band_layout, invalid_scl):
    dn = _dn(1500, (4, 4))
    scl = np.full((4, 4), 4, dtype=np.uint8)
    new = read_user_tif(write_user_tif(tmp_path / N0512_NAME, dn, scl), band_layout, invalid_scl)
    old = read_user_tif(write_user_tif(tmp_path / N0300_NAME, dn, scl), band_layout, invalid_scl)
    np.testing.assert_allclose(new.reflectance, 0.05)
    np.testing.assert_allclose(old.reflectance, 0.15)


def test_read_user_tif_follows_band_layout(tmp_path, invalid_scl):
    dn = np.stack([np.full((2, 2), v, dtype=np.uint16) for v in (1100, 1200, 1300, 1400)])
    scl = np.full((2, 2), 4, dtype=np.uint8)
    path = write_user_tif(tmp_path / N0512_NAME, dn, scl)
    scene = read_user_tif(path, ("B02", "B03", "B04", "B08", "SCL"), invalid_scl)
    np.testing.assert_allclose(scene.reflectance[:, 0, 0], [0.01, 0.02, 0.03, 0.04])
