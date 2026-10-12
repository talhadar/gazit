"""Blocked prediction: seam-free equality with whole-image prediction, COG output, safety."""

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp

from conftest import CLASS_DN, TIF_NAME, write_user_tif
from landcover.classes import CLASS_COLORS, NODATA
from landcover.features import HALO
from landcover.predict import iter_blocks, predict_file

HEIGHT, WIDTH = 560, 600


@pytest.fixture(scope="module")
def input_tif(tmp_path_factory):
    """A patchy synthetic scene with a cloud and a swath edge crossing block borders."""
    rng = np.random.default_rng(1)
    patches = rng.integers(0, 4, size=(HEIGHT // 8, WIDTH // 8))
    labels = np.kron(patches, np.ones((8, 8), dtype=int))
    dn = np.zeros((4, HEIGHT, WIDTH), dtype=np.int32)
    for cls, values in CLASS_DN.items():
        for b, v in enumerate(values):
            dn[b][labels == cls] = v
    dn = (dn + rng.integers(-300, 300, size=dn.shape)).astype(np.uint16)
    scl = np.full((HEIGHT, WIDTH), 4, dtype=np.uint8)
    scl[200:330, 230:300] = 9  # cloud straddling the 256-pixel block borders
    dn[:, :, 540:] = 0  # outside the swath
    return write_user_tif(tmp_path_factory.mktemp("input") / TIF_NAME, dn, scl)


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def test_blocks_tile_the_image_exactly_once():
    seen = np.zeros((HEIGHT, WIDTH), dtype=int)
    for core, read, crop in iter_blocks(WIDTH, HEIGHT, 256, HALO):
        seen[core.row_off : core.row_off + core.height, core.col_off : core.col_off + core.width] += 1
        assert read.row_off >= 0 and read.col_off >= 0
        assert read.row_off + read.height <= HEIGHT and read.col_off + read.width <= WIDTH
        assert crop[0].start == core.row_off - read.row_off
        assert crop[1].start == core.col_off - read.col_off
        assert crop[0].stop - crop[0].start == core.height
    assert (seen == 1).all()


def test_blocked_prediction_matches_whole_image(input_tif, trained_bundle, tmp_path):
    whole = tmp_path / "whole.tif"
    blocked = tmp_path / "blocked.tif"
    predict_file(input_tif, trained_bundle, whole, block_size=4096)
    predict_file(input_tif, trained_bundle, blocked, block_size=256)
    whole_classes, blocked_classes = _read(whole), _read(blocked)

    assert (whole_classes[200:330, 230:300] == NODATA).all()
    assert (whole_classes[:, 540:] == NODATA).all()
    assert len(set(np.unique(whole_classes)) - {NODATA}) == 4
    np.testing.assert_array_equal(blocked_classes, whole_classes)


def test_output_is_cog_with_color_table_on_input_grid(input_tif, trained_bundle, tmp_path):
    output = tmp_path / "classes.tif"
    counts = predict_file(input_tif, trained_bundle, output, block_size=256)

    with rasterio.open(input_tif) as src, rasterio.open(output) as out:
        assert (out.crs, out.transform, out.width, out.height) == (
            src.crs, src.transform, src.width, src.height
        )
        assert out.dtypes[0] == "uint8" and out.nodata == NODATA
        assert out.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert out.compression.name.lower() == "deflate"
        assert out.profile["tiled"]
        assert out.overviews(1)
        assert out.colorinterp[0] == ColorInterp.palette
        colormap = out.colormap(1)
        for code, rgba in CLASS_COLORS.items():
            assert colormap[code] == rgba
        written = out.read(1)
    assert sum(counts.values()) == HEIGHT * WIDTH
    assert counts[NODATA] == np.count_nonzero(written == NODATA)


def test_refuses_to_overwrite_unless_asked(input_tif, trained_bundle, tmp_path):
    output = tmp_path / "classes.tif"
    output.write_bytes(b"earlier result")
    with pytest.raises(FileExistsError, match="--overwrite"):
        predict_file(input_tif, trained_bundle, output)
    assert output.read_bytes() == b"earlier result"

    predict_file(input_tif, trained_bundle, output, overwrite=True)
    assert _read(output).shape == (HEIGHT, WIDTH)


def test_writes_nothing_but_the_output(input_tif, trained_bundle, tmp_path):
    output = tmp_path / "out" / "classes.tif"
    predict_file(input_tif, trained_bundle, output, block_size=256)
    assert [p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()] == [
        output.relative_to(tmp_path)
    ]
    assert sorted(p.name for p in input_tif.parent.iterdir()) == [TIF_NAME]


def test_reports_block_progress(input_tif, trained_bundle, tmp_path):
    calls = []
    predict_file(
        input_tif,
        trained_bundle,
        tmp_path / "classes.tif",
        block_size=256,
        progress=lambda done, total: calls.append((done, total)),
    )
    assert calls == [(i, 9) for i in range(1, 10)]
