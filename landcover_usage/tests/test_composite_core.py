import numpy as np

from landcover.composite_core import (
    Acquisition, CompositeParams, apply_plan, bad_mask_20m, composite_month, dilate,
    plan_composite, _up,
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


def test_acquisition_in_both_passes_loaded_once():
    # top: SCL 8 (bad, but fallback class); bottom: clean -> one acquisition, both passes
    s = scl_full(4); s[:4, :] = 8
    p = CompositeParams(dilation_px=0)
    plan = plan_composite([s], p)
    assert plan.clean_mask(0).any() and plan.fallback_mask(0).any()
    calls = []
    r = composite_month([acq(1, s, 1, calls)], p)
    assert calls == [1] and r.scenes_used == [0]
    assert (r.quality[:8] == 1).all() and (r.quality[8:] == 0).all()


def test_plan_is_ordered_and_skips_noncontributing():
    calls = []
    acqs = [acq(1, scl_full(4), 1, calls), acq(2, scl_full(4), 2, calls),
            acq(3, scl_full(4), 3, calls)]
    plan = plan_composite([a.scl for a in acqs])
    assert plan.needed == (0,)
    apply_plan(plan, acqs)
    assert calls == [1]


def test_on_done_called_per_needed_acquisition():
    s1 = scl_full(4); s1[:, :4] = 9
    done = []
    composite_month([acq(1, s1, 1), acq(2, scl_full(4), 2), acq(3, scl_full(4), 3)],
                    CompositeParams(dilation_px=0), on_done=done.append)
    assert done == [0, 1]


def _reference(acquisitions, params, shape):
    """Previous single-pass algorithm, kept as an oracle."""
    s = params.scale
    bands = np.zeros((5, *shape), np.int16); day = np.zeros(shape, np.int16)
    q = np.full(shape, 2, np.uint8); un = np.ones(shape, bool)

    def take(i, sel, qq):
        if sel.any():
            bands[:, sel] = acquisitions[i].load_bands()[:, sel]
            day[sel] = acquisitions[i].day; q[sel] = qq; un[sel] = False
    for i, a in enumerate(acquisitions):
        take(i, un & ~_up(bad_mask_20m(a.scl, params), s, shape), 0)
    for classes in (params.fallback_classes, None):
        for i, a in enumerate(acquisitions):
            u = _up(a.scl, s, shape)
            ok = np.isin(u, list(classes)) if classes else u != params.nodata_scl
            take(i, un & ok, 1)
    return bands, day, q


def test_plan_apply_matches_reference_on_random_inputs():
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(1, 6))
        acqs = [acq(d + 1, rng.choice([0, 1, 3, 4, 5, 8, 9, 10], size=(H, W)).astype(np.uint8),
                    int(rng.integers(1, 1000))) for d in range(n)]
        p = CompositeParams(dilation_px=int(rng.integers(0, 3)))
        r = composite_month(acqs, p)
        b, d, q = _reference(acqs, p, (2 * H, 2 * W))
        assert (r.bands == b).all() and (r.src_day == d).all() and (r.quality == q).all()


def test_windowed_plan_matches_full_plan_when_window_assignments_agree():
    rng = np.random.default_rng(7)
    scls = [rng.choice([0, 4, 5, 8, 9, 10], size=(H, W), p=[.05, .5, .1, .1, .15, .1]).astype(np.uint8)
            for _ in range(5)]
    p = CompositeParams()
    full = plan_composite(scls, p)
    for crop in [(0, 0, 16, 16), (3, 5, 7, 4), (15, 15, 1, 1), (4, 0, 9, 16)]:
        c, r, w, h = crop
        win = plan_composite(scls, p, crop=crop)
        assert win.owner.shape == (h, w)
        sel = (slice(r, r + h), slice(c, c + w))
        # clean pass is per-pixel independent of the window: must match the full plan exactly
        clean = full.kind[sel] == 0
        assert (win.owner[clean] == full.owner[sel][clean]).all() and (win.kind[win.kind == 0] == 0).all()
        assert ((win.kind == 0) == clean).all()


def test_windowed_apply_crops_bands_and_stops_early():
    calls = []
    s1 = scl_full(4); s1[:, :4] = 9      # left half cloudy in first acquisition only
    a, b = acq(1, s1, 10, calls), acq(5, scl_full(4), 20, calls)
    full = composite_month([a, b], CompositeParams(dilation_px=0))
    assert calls == [1, 5]
    calls.clear()
    win = composite_month([a, b], CompositeParams(dilation_px=0), crop=(10, 2, 4, 6))
    assert calls == [1] and win.bands.shape == (5, 6, 4)
    assert (win.src_day == full.src_day[2:8, 10:14]).all()


def test_crop_outside_tile_raises():
    import pytest
    with pytest.raises(ValueError):
        plan_composite([scl_full(4)], crop=(10, 10, 20, 20))
