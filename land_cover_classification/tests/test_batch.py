"""Batch prediction: input expansion, derived output names, skip/overwrite, partial failure."""

import numpy as np
import pytest
import rasterio
from typer.testing import CliRunner

from conftest import TIF_NAME, synthetic_image, write_user_tif
from landcover.bundle import save_bundle
from landcover.cli import app
from landcover.predict import derive_output_path, expand_inputs

runner = CliRunner()


@pytest.fixture
def scenes(tmp_path):
    rng = np.random.default_rng(2)
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a", "b"):
        dn, scl, _ = synthetic_image(rng)
        write_user_tif(folder / TIF_NAME.replace("T36RXV", f"T36{name.upper()}"), dn, scl)
    return folder


@pytest.fixture
def model_path(trained_bundle, tmp_path):
    path = tmp_path / "model.json"
    save_bundle(trained_bundle, path)
    return path


def _predict(*args):
    return runner.invoke(app, ["predict", *map(str, args)])


def test_expand_inputs_handles_folder_glob_and_file(scenes):
    files = sorted(scenes.glob("*.tif"))
    assert expand_inputs([str(scenes)]) == files
    assert expand_inputs([str(scenes / "*.tif")]) == files
    assert expand_inputs([str(files[0]), str(scenes)]) == files  # de-duplicated
    assert expand_inputs([str(scenes / "nothing*.tif")]) == []


def test_folder_is_classified_into_output_folder(scenes, model_path, tmp_path):
    out = tmp_path / "out"
    result = _predict(scenes, "-m", model_path, "-o", out)
    assert result.exit_code == 0, result.output
    for src in scenes.glob("*.tif"):
        with rasterio.open(derive_output_path(src, out)) as dst:
            assert dst.count == 1 and dst.dtypes[0] == "uint8"
    assert "2 classified, 0 skipped, 0 failed" in result.output


def test_existing_outputs_are_skipped_unless_overwrite(scenes, model_path, tmp_path):
    out = tmp_path / "out"
    assert _predict(scenes, "-m", model_path, "-o", out).exit_code == 0
    first = sorted(out.glob("*.tif"))[0]
    mtime = first.stat().st_mtime_ns

    again = _predict(scenes, "-m", model_path, "-o", out)
    assert again.exit_code == 0 and "0 classified, 2 skipped" in again.output
    assert first.stat().st_mtime_ns == mtime

    forced = _predict(scenes, "-m", model_path, "-o", out, "--overwrite")
    assert forced.exit_code == 0 and "2 classified, 0 skipped" in forced.output


def test_failing_file_does_not_abort_batch(scenes, model_path, tmp_path):
    bad = scenes / "bad_N0512.tif"
    bad.write_bytes(b"not a tiff")
    out = tmp_path / "out"
    result = _predict(scenes, "-m", model_path, "-o", out)
    assert result.exit_code == 1
    assert "2 classified, 0 skipped, 1 failed" in result.output
    assert len(list(out.glob("*.tif"))) == 2


def test_single_file_output_path_and_refusal(scenes, model_path, tmp_path):
    src = sorted(scenes.glob("*.tif"))[0]
    out = tmp_path / "one.tif"
    assert _predict(src, "-m", model_path, "-o", out).exit_code == 0
    assert out.exists()
    assert _predict(src, "-m", model_path, "-o", out).exit_code == 1


def test_several_inputs_reject_file_output(scenes, model_path, tmp_path):
    result = _predict(scenes, "-m", model_path, "-o", tmp_path / "x.tif")
    assert result.exit_code == 1
    assert not (tmp_path / "x.tif").exists()


def test_no_match_is_an_error(scenes, model_path, tmp_path):
    assert _predict(scenes / "zzz*.tif", "-m", model_path, "-o", tmp_path / "o").exit_code == 1
