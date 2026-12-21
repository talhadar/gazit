import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from landcover import urban_greenery as ug

CODES = ug.Codes(agricultural=1, human_made=2, other=3)
NO_EVENTS = np.zeros((120, 120), bool)


def town(gap: int) -> np.ndarray:
    """Built-up land with open land east of it (cols 100+) and a park (rows/cols 35-85) whose irrigated lawn is
    mapped as crop. An open strip ``gap`` px wide runs from the park to the open land; a field lies outside."""
    a = np.full((120, 120), 2, np.uint8)
    a[:, 100:] = 3
    a[35:85, 35:85] = 3
    a[55:65, 55:65] = 1
    top = 60 - gap // 2
    a[top:top + gap, 85:100] = 3
    a[10:20, 105:115] = 1
    return a


@pytest.mark.parametrize("gap, relabelled", [(20, True), (40, False)])
def test_built_up_gaps_up_to_300m_close_the_envelope(gap, relabelled):
    mask = ug.urban_greenery(town(gap), NO_EVENTS, CODES, pixel_m=10)
    assert mask[55:65, 55:65].all() == relabelled and mask.sum() == (100 if relabelled else 0)


def test_patches_reaching_outside_or_touching_the_grid_edge_stay_crop():
    a = town(0)
    a[60, 60:120] = 1                      # the park's lawn now runs through the town to the grid edge
    a[0:3, 0:3] = 1
    assert not ug.urban_greenery(a, NO_EVENTS, CODES, pixel_m=10).any()


@pytest.mark.parametrize("step, relabelled", [(2, False), (4, True)])
def test_cultivation_safeguard_keeps_patches_worked_that_year(step, relabelled):
    events = NO_EVENTS.copy()
    events[55:65, 55:65:step] = True    # every 2nd column: half the patch keeps it; every 4th: 30%, scattered
    mask = ug.urban_greenery(town(0), events, CODES, pixel_m=10)
    assert mask[55:65, 55:65].all() == relabelled


def test_field_safeguard_keeps_a_cultivated_field_inside_a_large_merged_patch():
    a = town(0)
    a[40:80, 40:80] = 1                                # park lawn, 16 ha, merged with a field
    events = NO_EVENTS.copy()
    events[42:52, 42:52] = True                        # 1 ha field: 6% of the patch, so the patch safeguard fails
    events[77:80, 77:80] = True                        # 0.09 ha corner: locally cultivated, but too small
    mask = ug.urban_greenery(a, events, CODES, pixel_m=10)
    assert not mask[43:51, 43:51].any()
    assert mask[77:80, 77:80].all() and mask[60:70, 60:70].all()


def test_cultivation_event_needs_a_bare_and_a_green_valid_month(tmp_path):
    def month(red, nir, quality, name):
        path = tmp_path / f"{name}.tif"
        data = np.zeros((7, 1, 3), np.int16)
        data[2], data[3], data[6] = red, nir, quality
        with rasterio.open(path, "w", driver="GTiff", count=7, height=1, width=3, dtype="int16",
                           crs="EPSG:32636", transform=Affine(10, 0, 0, 0, -10, 0)) as dst:
            dst.write(data)
        return path
    # pixel 0: bare then green; pixel 1: always green; pixel 2: the bare month is cloudy (quality 2)
    images = [month([1000, 500, 1000], [1200, 2500, 1200], [0, 0, 2], "a"),
              month([500, 500, 500], [2500, 2500, 2500], [0, 0, 0], "b")]
    assert ug.cultivation_events(*ug.ndvi_range(images)).tolist() == [[True, False, False]]


def test_needs_agricultural_human_made_and_other_classes():
    assert ug.codes_from_names({"0": "water", "1": "agricultural", "2": "human_made", "3": "other"}) == CODES
    with pytest.raises(ValueError, match="human_made"):
        ug.codes_from_names({0: "water", 1: "agricultural", 3: "other"})
