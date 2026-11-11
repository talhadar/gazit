import numpy as np

from landcover.composite_core import (
    Acquisition, CompositeParams, composite_month, dilate,
)

H = W = 8  # 20 m grid -> 16x16 at 10 m


def acq(day, scl, value, calls=None):
    def load():
        if calls is not None:
            calls.append(day)
        return np.full((5, 2 * scl.shape[0], 2 * scl.shape[1]), value, dtype=np.int16)
    return Acquisition(day, scl, load)


def scl_full(v):
    return np.full((H, W), v, dtype=np.uint8)


def test_first_acquisition_is_base_and_no_load_of_unneeded():
    calls = []
    r = composite_month([acq(2, scl_full(4), 100, calls), acq(9, scl_full(4), 200, calls)])
    assert (r.bands == 100).all() and (r.src_day == 2).all() and (r.quality == 0).all()
    assert calls == [2] and r.scenes_used == [0]


def test_bad_pixels_filled_in_order():
    s1 = scl_full(4); s1[:, :4] = 9
    s2 = scl_full(4); s2[:, :2] = 8  # still bad at far left
    s3 = scl_full(4)
    r = composite_month([acq(1, s1, 10), acq(5, s2, 20), acq(9, s3, 30)],
                        CompositeParams(dilation_px=0))
    # cols 0-1 (20m) -> 10m cols 0-3: bad in s1,s2 -> s3
    assert (r.src_day[:, :4] == 9).all()
    # 20m cols 2-3 -> 10m cols 4-7: bad in s1, clean in s2
    assert (r.src_day[:, 4:8] == 5).all()
    assert (r.src_day[:, 8:] == 1).all()
    assert (r.quality == 0).all()


def test_valid_classes_kept():
    for v in (2, 4, 5, 6, 7, 11):
        r = composite_month([acq(1, scl_full(v), 7), acq(2, scl_full(4), 8)])
        assert (r.src_day == 1).all(), v


def test_bad_classes_rejected_without_fallback_source():
    for v in (1, 3, 9):
        r = composite_month([acq(1, scl_full(v), 7), acq(2, scl_full(4), 8)])
        assert (r.src_day == 2).all(), v


def test_dilation_cloud_only_two_px_at_20m():
    s = scl_full(4); s[4, 4] = 9
    r = composite_month([acq(1, s, 10), acq(2, scl_full(4), 20)])
    filled = r.src_day[::2, ::2] == 2  # one sample per 20 m cell
    ys, xs = np.where(filled)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (2, 6, 2, 6)
    assert filled.sum() == 25


def test_no_dilation_around_nodata():
    s = scl_full(4); s[4, 4] = 0
    r = composite_month([acq(1, s, 10), acq(2, scl_full(4), 20)])
    assert (r.src_day[::2, ::2] == 2).sum() == 1


def test_dilate_helper():
    m = np.zeros((5, 5), bool); m[2, 2] = True
    assert dilate(m, 1).sum() == 9 and dilate(m, 0).sum() == 1


def test_fallback_prefers_medium_cloud_or_cirrus_over_other_data():
    # bad everywhere in both; first is cloud-high(9), second cirrus(10), third medium(8)
    r = composite_month([acq(1, scl_full(9), 1), acq(2, scl_full(10), 2), acq(3, scl_full(8), 3)],
                        CompositeParams(dilation_px=0))
    assert (r.src_day == 2).all() and (r.quality == 1).all() and (r.bands == 2).all()


def test_fallback_to_first_with_data():
    r = composite_month([acq(1, scl_full(0), 1), acq(2, scl_full(9), 2), acq(3, scl_full(3), 3)])
    assert (r.src_day == 2).all() and (r.quality == 1).all()


def test_fallback_uses_own_scl_not_dilated():
    # pixel is SCL 8 itself; neighbours cloud 9 dilate over it.
    s = scl_full(9); s[4, 4] = 8
    r = composite_month([acq(1, s, 5)])
    assert r.src_day[8, 8] == 1 and r.quality[8, 8] == 1


def test_nodata_everywhere():
    r = composite_month([acq(1, scl_full(0), 1), acq(2, scl_full(0), 2)])
    assert (r.quality == 2).all() and (r.src_day == 0).all() and (r.bands == 0).all()
    assert r.scenes_used == []


def test_stack_shape_dtype():
    r = composite_month([acq(1, scl_full(4), 1)])
    st = r.stack()
    assert st.shape == (7, 2 * H, 2 * W) and st.dtype == np.int16
