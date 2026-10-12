import numpy as np

from landcover.classes import AGRICULTURAL, BUILT_UP, NODATA, OTHER, WATER, map_worldcover


def test_worldcover_mapping():
    worldcover = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100, 0], dtype=np.uint8)
    expected = [OTHER] * 3 + [AGRICULTURAL, BUILT_UP] + [OTHER] * 2 + [WATER] + [OTHER] * 3 + [NODATA]
    np.testing.assert_array_equal(map_worldcover(worldcover), expected)


def test_unknown_worldcover_code_is_nodata():
    assert map_worldcover(np.array([7, 255], dtype=np.uint8)).tolist() == [NODATA, NODATA]
