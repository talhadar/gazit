"""Live checks against Microsoft Planetary Computer. Run with: uv run pytest -m network"""

import numpy as np
import pytest

from landcover import planetary
from landcover.classes import map_worldcover
from landcover.imagery import baseline_from_item_properties

pytestmark = pytest.mark.network

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CAIRO = (31.20, 30.02)


@pytest.fixture(scope="module")
def catalog():
    return planetary.open_catalog(STAC_URL)


def test_stream_s2_chip_and_worldcover_labels(catalog):
    items = planetary.find_scenes(catalog, *CAIRO, year=2021, max_cloud=5)
    assert items
    item = items[0]
    assert baseline_from_item_properties(item.properties) > 0

    chip = planetary.read_s2_chip(item, *CAIRO, size=128, invalid_scl=(0, 1, 3, 8, 9, 10))
    assert chip is not None
    assert chip.scene.reflectance.shape == (4, 128, 128)
    assert chip.scene.valid.mean() > 0.5
    # Plausible surface reflectance once the scale (and any offset) is applied.
    assert 0.0 < np.nanmedian(chip.scene.reflectance) < 0.6

    with_halo = planetary.read_s2_chip(
        item, *CAIRO, size=128, invalid_scl=(0, 1, 3, 8, 9, 10), halo=15
    )
    assert with_halo.scene.reflectance.shape == (4, 158, 158)
    assert with_halo.transform == chip.transform
    np.testing.assert_array_equal(
        with_halo.crop(with_halo.scene.reflectance), chip.scene.reflectance
    )

    labels = map_worldcover(planetary.read_worldcover(catalog, chip.crs, chip.transform, 128))
    assert labels.shape == (128, 128)
    assert set(np.unique(labels)) <= {0, 1, 2, 3, 255}
    assert (labels == 2).mean() > 0.2  # central Cairo is mostly Built-up


def test_worldcover_fractions_on_land_and_at_sea(catalog):
    lookup = planetary.WorldCoverFractions(catalog, chip_size=256, min_land_fraction=0.9)
    cairo = lookup(*CAIRO)
    assert cairo is not None
    assert sum(cairo) == pytest.approx(1.0)
    assert cairo[2] > 0.2  # Built-up
    assert lookup(5.0, 40.0) is None  # open Mediterranean
