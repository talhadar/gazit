"""Input validation and safety checks: layout, offset override, range warning, empty input."""

import dataclasses
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import BAND_LAYOUT, TIF_NAME, synthetic_image, write_user_tif
from landcover.imagery import (
    InputError,
    NoUsablePixelsError,
    ReflectanceWarning,
    read_user_tif,
)
from landcover.predict import IncompatibleModelError, predict_file

RENAMED = "my_renamed_tile.tif"


def _write(path, count=5, dtype="uint16", descriptions=BAND_LAYOUT, fill=2000, scl_value=4):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype=dtype,
        count=count,
        width=16,
        height=16,
        crs="EPSG:32636",
        transform=from_origin(600000, 3500040, 10, 10),
    ) as dst:
        data = np.full((count, 16, 16), fill, dtype=dtype)
        data[min(4, count - 1)] = scl_value
        dst.write(data)
        if descriptions is not None:
            dst.descriptions = descriptions
    return path


def test_wrong_band_count_is_rejected(tmp_path, band_layout, invalid_scl):
    path = _write(tmp_path / TIF_NAME, count=4, descriptions=None)
    with pytest.raises(InputError, match="expected 5 bands.*found 4"):
        read_user_tif(path, band_layout, invalid_scl)


def test_wrong_dtype_is_rejected(tmp_path, band_layout, invalid_scl):
    path = _write(tmp_path / TIF_NAME, dtype="float32")
    with pytest.raises(InputError, match="uint16.*band 1 is float32"):
        read_user_tif(path, band_layout, invalid_scl)


def test_contradicting_band_descriptions_are_rejected(tmp_path, band_layout, invalid_scl):
    swapped = ("B02", "B04", "B03", "B08", "SCL")
    path = _write(tmp_path / TIF_NAME, descriptions=swapped)
    with pytest.raises(InputError, match="band 2 is described as 'B04'.*expects 'B03'"):
        read_user_tif(path, band_layout, invalid_scl)


def test_missing_descriptions_are_accepted(tmp_path, band_layout, invalid_scl):
    path = _write(tmp_path / TIF_NAME, descriptions=None)
    assert read_user_tif(path, band_layout, invalid_scl).valid.all()


def test_offset_override_both_ways_beats_file_name(tmp_path, band_layout, invalid_scl):
    new = _write(tmp_path / TIF_NAME)  # N0512 -> offset by default
    forced_off = read_user_tif(new, band_layout, invalid_scl, apply_offset=False)
    np.testing.assert_allclose(forced_off.reflectance, 0.2)
    old = _write(tmp_path / "S2B_MSIL2A_20210319T082639_N0300_R021_T36RUU_20210319T221500.tif")
    forced_on = read_user_tif(old, band_layout, invalid_scl, apply_offset=True)
    np.testing.assert_allclose(forced_on.reflectance, 0.1)


def test_unparseable_name_needs_an_override(tmp_path, band_layout, invalid_scl):
    path = _write(tmp_path / RENAMED)
    with pytest.raises(InputError, match="--offset"):
        read_user_tif(path, band_layout, invalid_scl)
    np.testing.assert_allclose(
        read_user_tif(path, band_layout, invalid_scl, apply_offset=True).reflectance, 0.1
    )


@pytest.fixture
def tif(tmp_path):
    dn, scl, _ = synthetic_image(np.random.default_rng(3))
    return write_user_tif(tmp_path / TIF_NAME, dn, scl), dn, scl


def test_implausible_reflectance_warns(tif, trained_bundle, tmp_path):
    path, _, _ = tif
    # The offset is subtracted from data that never carried it: much of the scene goes negative.
    low = _write(tmp_path / TIF_NAME.replace("T36RXV", "T36LOW"), fill=200)
    with pytest.warns(ReflectanceWarning, match="outside"):
        predict_file(low, trained_bundle, tmp_path / "low.tif")


def test_plausible_reflectance_does_not_warn(tif, trained_bundle, tmp_path):
    path, _, _ = tif
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReflectanceWarning)
        predict_file(path, trained_bundle, tmp_path / "ok.tif")


def test_fully_masked_input_fails_without_writing(trained_bundle, tmp_path):
    cloudy = _write(tmp_path / TIF_NAME, scl_value=9)
    output = tmp_path / "out.tif"
    with pytest.raises(NoUsablePixelsError, match="no usable pixels"):
        predict_file(cloudy, trained_bundle, output)
    assert not output.exists()


def test_all_zero_input_fails(trained_bundle, tmp_path):
    empty = _write(tmp_path / TIF_NAME, fill=0, scl_value=4)
    with pytest.raises(NoUsablePixelsError):
        predict_file(empty, trained_bundle, tmp_path / "out.tif")


def test_predict_validates_layout_before_processing(trained_bundle, tmp_path):
    bad = _write(tmp_path / TIF_NAME, count=3, descriptions=None)
    with pytest.raises(InputError, match="expected 5 bands"):
        predict_file(bad, trained_bundle, tmp_path / "out.tif")


def test_predict_offset_override(trained_bundle, tmp_path):
    renamed = _write(tmp_path / RENAMED, fill=2000)
    with pytest.raises(InputError, match="--offset"):
        predict_file(renamed, trained_bundle, tmp_path / "a.tif")
    counts = predict_file(renamed, trained_bundle, tmp_path / "b.tif", apply_offset=True)
    assert sum(counts.values()) == 16 * 16


def test_bundle_with_other_feature_version_is_rejected(tif, trained_bundle, tmp_path):
    path, _, _ = tif
    stale = dataclasses.replace(trained_bundle, feature_version="v0-stale")
    output = tmp_path / "out.tif"
    with pytest.raises(IncompatibleModelError, match="v0-stale"):
        predict_file(path, stale, output)
    assert not output.exists()


def test_bundle_with_other_feature_list_is_rejected(tif, trained_bundle, tmp_path):
    path, _, _ = tif
    stale = dataclasses.replace(trained_bundle, feature_names=trained_bundle.feature_names[:-1])
    with pytest.raises(IncompatibleModelError, match="feature list"):
        predict_file(path, stale, tmp_path / "out.tif")
