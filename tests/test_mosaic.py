import json

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from shapely.geometry import Polygon, box

from landcover.aoi import GridTile, Aoi, build_plan
from landcover.composite_io import BAND_NAMES, _write_cog
from landcover.mosaic import (MosaicError, download_missing, mosaic_month, polygon_mask, project_geometry,
                              target_grid)

EPSG = 32636
YEAR, MONTH = 2024, 3
# Triangle, so that the bounding box has pixels outside the polygon.
AOI = Polygon([(33.50, 31.50), (33.53, 31.50), (33.50, 31.53)])
POLY = project_geometry(AOI, 4326, EPSG)
TRANSFORM, H, W = target_grid(POLY)


def tile_stack(rows, cols, band0, day, quality):
    n = (rows.stop - rows.start, cols.stop - cols.start)
    s = np.zeros((7, *n), dtype=np.int16)
    for b in range(5):
        s[b] = band0 + b
    s[5] = day
    s[6] = quality
    return s


def write_tile(tmp_path, name, col0, col1, band0, day, quality=0, epsg=EPSG, row0=-20, row1=None):
    """Composite whose pixel columns [col0, col1) / rows [row0, row1) sit on the target grid."""
    row1 = H + 20 if row1 is None else row1
    stack = tile_stack(slice(row0, row1), slice(col0, col1), band0, day, 0)
    stack[6] = quality
    tr = Affine(10, 0, TRANSFORM.c + col0 * 10, 0, -10, TRANSFORM.f - row0 * 10)
    path = tmp_path / f"{name}.tif"
    _write_cog(path, stack, tr, CRS.from_epsg(epsg))
    return path, stack, (row0, col0)


def grid_tile(name, epsg=EPSG):
    return GridTile(name, epsg, box(33.0, 31.0, 34.0, 32.0))


def run(tmp_path, paths, tiles=("A", "B"), **kw):
    comp = lambda t, y, m: paths.get(t, tmp_path / f"missing_{t}.tif")
    return mosaic_month(AOI, [grid_tile(t) for t in tiles], YEAR, MONTH, tmp_path / "out.tif",
                        composite_for=comp, **kw)


def read(res):
    with rasterio.open(res.image) as ds:
        return ds.read(), ds


@pytest.fixture
def two_tiles(tmp_path):
    mid = W // 2
    a, sa, oa = write_tile(tmp_path, "A", -20, mid + 30, 100, 1)
    b, sb, ob = write_tile(tmp_path, "B", mid - 30, W + 20, 200, 2)
    return tmp_path, {"A": a, "B": b}, (sa, oa), (sb, ob), mid


def test_merged_file_has_composite_layout(two_tiles):
    tmp, paths, *_ = two_tiles
    res = run(tmp, paths)
    with rasterio.open(res.image) as ds:
        data = ds.read()
        assert list(ds.descriptions) == BAND_NAMES
        assert ds.crs.to_epsg() == EPSG and ds.res == (10, 10) and ds.nodata is None
    assert data.shape == (7, H, W) and data.dtype == np.int16


def test_overlap_rule_and_single_source_tile(two_tiles):
    tmp, paths, *_ = two_tiles
    mid = W // 2
    # rewrite both tiles with controlled quality inside the overlap [mid-30, mid+30)
    def qual(ncols, cases):
        q = np.zeros((H + 40, ncols), dtype=np.uint8)
        for (r, c), v in cases.items():
            q[r + 20, c] = v
        return q
    ca, cb = mid + 50, W + 20 - (mid - 30)
    # overlap columns in A-local = mid-30+20.. ; in B-local = 0..
    qa = qual(ca, {(5, mid - 20 + 20): 2, (6, mid - 20 + 20): 1, (7, mid - 20 + 20): 0, (8, mid - 20 + 20): 1})
    qb = qual(cb, {(5, 10): 0, (6, 10): 0, (7, 10): 1, (8, 10): 1})
    a, *_ = write_tile(tmp, "A", -20, mid + 30, 100, 1, quality=qa)
    b, *_ = write_tile(tmp, "B", mid - 30, W + 20, 200, 2, quality=qb)
    data, _ = read(run(tmp, {"A": a, "B": b}, mask=False))
    col = mid - 20  # global column of overlap pixel
    assert (data[0, 5, col], data[5, 5, col], data[6, 5, col]) == (200, 2, 0)   # nodata vs clean -> B
    assert (data[0, 6, col], data[5, 6, col], data[6, 6, col]) == (200, 2, 0)   # fallback vs clean -> B
    assert (data[0, 7, col], data[5, 7, col], data[6, 7, col]) == (100, 1, 0)   # clean vs fallback -> A
    assert (data[0, 8, col], data[5, 8, col], data[6, 8, col]) == (100, 1, 1)   # tie -> alphabetical A
    # every pixel is one tile's: reflectance and day always agree
    assert np.all(((data[0] == 100) & (data[5] == 1)) | ((data[0] == 200) & (data[5] == 2)) | (data[0] == 0))


def test_same_zone_data_is_bit_identical_where_it_wins(two_tiles):
    tmp, paths, (sa, oa), (sb, ob), mid = two_tiles
    data, _ = read(run(tmp, paths, mask=False))
    # A-only columns 0..mid-31, B-only columns mid+30..W-1
    np.testing.assert_array_equal(data[:, :, :mid - 30], sa[:, 20:20 + H, 20:20 + mid - 30])
    np.testing.assert_array_equal(data[:, :, mid + 30:], sb[:, 20:20 + H, 60:60 + (W - mid - 30)])


def test_gradient_values_survive_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    stack = rng.integers(0, 4000, (7, H, W)).astype(np.int16)
    stack[5] = rng.integers(1, 31, (H, W))
    stack[6] = 0
    p = tmp_path / "A.tif"
    _write_cog(p, stack, TRANSFORM, CRS.from_epsg(EPSG))
    data, _ = read(run(tmp_path, {"A": p}, tiles=("A",), mask=False))
    np.testing.assert_array_equal(data, stack)


def test_mask_outside_polygon(two_tiles):
    tmp, paths, *_ = two_tiles
    inside = polygon_mask(POLY, TRANSFORM, H, W)
    assert 0 < inside.sum() < inside.size
    masked, _ = read(run(tmp, paths))
    assert np.all(masked[:5][:, ~inside] == 0) and np.all(masked[6][~inside] == 2)
    assert np.all(masked[0][inside] > 0)
    plain, _ = read(run(tmp, paths, mask=False))
    assert np.all(plain[0] > 0) and np.all(plain[6] == 0)


def test_stats_count_only_pixels_inside_polygon(tmp_path):
    inside = polygon_mask(POLY, TRANSFORM, H, W)
    quality = np.where(inside, 0, 2).astype(np.uint8)  # bad data only outside the polygon
    quality[inside & (np.arange(H)[:, None] % 4 == 0)] = 1  # 1/4-ish of rows fallback inside
    stack = np.ones((7, H, W), dtype=np.int16)
    stack[6] = quality
    p = tmp_path / "A.tif"
    _write_cog(p, stack, TRANSFORM, CRS.from_epsg(EPSG))
    res = run(tmp_path, {"A": p}, tiles=("A",))
    expect_fb = 100 * (quality[inside] == 1).mean()
    assert res.stats["pct_nodata"] == 0
    assert res.stats["pct_fallback"] == pytest.approx(expect_fb, abs=1e-3)
    assert res.stats["pct_clean"] + res.stats["pct_fallback"] == pytest.approx(100, abs=1e-2)
    assert res.stats["pixels_in_polygon"] == int(inside.sum())
    assert json.loads(res.stats_path.read_text())["pct_fallback"] == res.stats["pct_fallback"]
    assert res.stats_path == tmp_path / "out.stats.json"


def test_stats_include_scenes_used_per_tile(two_tiles):
    tmp, paths, *_ = two_tiles
    comp_stats = tmp / "scenes.json"
    from landcover import mosaic as M
    orig = M.composite_stats_path
    M.composite_stats_path = lambda t, y, m: tmp / f"{t}.stats.json"
    try:
        (tmp / "A.stats.json").write_text(json.dumps({"scenes_available": 5, "scenes_used": 3,
                                                       "used_products": ["p1", "p2", "p3"]}))
        res = run(tmp, paths)
    finally:
        M.composite_stats_path = orig
    assert res.stats["tiles"]["A"]["scenes_used"] == 3
    assert res.stats["tiles"]["A"]["used_products"] == ["p1", "p2", "p3"]
    assert res.stats["tiles"]["B"].keys() == {"pixels_won"}
    assert res.stats["tiles"]["A"]["pixels_won"] + res.stats["tiles"]["B"]["pixels_won"] == H * W


def test_buffer_enlarges_the_image_and_keeps_polygon_stats(two_tiles):
    tmp, paths, *_ = two_tiles
    base = run(tmp, paths)
    buf = run(tmp, paths, buffer_px=16)
    assert (buf.stats["height"], buf.stats["width"]) == (H + 32, W + 32)
    assert buf.stats["pixels_in_polygon"] == base.stats["pixels_in_polygon"]


def test_missing_tile_is_reported_and_none_is_an_error(two_tiles):
    tmp, paths, *_ = two_tiles
    res = run(tmp, {"A": paths["A"]})
    assert res.missing_tiles == ["B"]
    with pytest.raises(MosaicError, match="no cached composite"):
        run(tmp, {})


# ---- cross-zone ---------------------------------------------------------------------------------

OTHER = 32637  # neighbouring UTM zone; the target (and the polygon centroid) is zone 36


def write_other_zone_tile(tmp_path, name, fill, margin_m=600.0):
    """A tile in EPSG:32637 on its own 10 m grid covering the whole target area (+ margin).
    ``fill(h, w)`` returns the (7, h, w) int16 stack."""
    left, bottom = TRANSFORM.c, TRANSFORM.f - H * 10
    right, top = TRANSFORM.c + W * 10, TRANSFORM.f
    l, b, r, t = transform_bounds(CRS.from_epsg(EPSG), CRS.from_epsg(OTHER), left, bottom, right, top)
    l, t = np.floor((l - margin_m) / 10) * 10, np.ceil((t + margin_m) / 10) * 10
    r, b = np.ceil((r + margin_m) / 10) * 10, np.floor((b - margin_m) / 10) * 10
    h, w = int(round((t - b) / 10)), int(round((r - l) / 10))
    stack = fill(h, w)
    path = tmp_path / f"{name}.tif"
    _write_cog(path, stack, Affine(10, 0, l, 0, -10, t), CRS.from_epsg(OTHER))
    return path


def flat(band0, day, quality):
    def make(h, w):
        s = np.zeros((7, h, w), dtype=np.int16)
        for b in range(5):
            s[b] = band0 + b
        s[5], s[6] = day, quality
        return s
    return make


def test_zone_straddling_area_gives_one_seamless_image(tmp_path):
    mid = W // 2
    a, sa, _ = write_tile(tmp_path, "A", -20, mid, 100, 1)  # target zone, left half only
    b = write_other_zone_tile(tmp_path, "B", flat(200, 2, 0))  # other zone, covers everything
    res = run(tmp_path, {"A": a, "B": b}, mask=False)
    data, ds = read(res)
    assert ds.crs.to_epsg() == EPSG and data.shape == (7, H, W)
    assert np.all(data[6] == 0), "no seam gaps: every pixel has a clean value"
    np.testing.assert_array_equal(data[:, :, :mid], sa[:, 20:20 + H, 20:20 + mid])  # same-zone untouched
    right = data[:, :, mid:]
    assert np.all(right[0] == 200) and np.all(right[4] == 204) and np.all(right[5] == 2)
    assert res.stats["tiles"]["B"]["pixels_won"] == H * (W - mid)


def test_other_zone_alone_covers_the_area_without_gaps(tmp_path):
    b = write_other_zone_tile(tmp_path, "B", flat(300, 5, 1))
    data, _ = read(run(tmp_path, {"B": b}, tiles=("B",), mask=False))
    assert np.all(data[6] == 1) and np.all(data[0] == 300) and np.all(data[5] == 5)


def test_day_and_quality_stay_categorical_after_reprojection(tmp_path):
    rng = np.random.default_rng(1)
    days, quals = np.array([3, 9, 17, 25], dtype=np.int16), np.array([0, 1], dtype=np.int16)

    def noisy(h, w):
        s = np.zeros((7, h, w), dtype=np.int16)
        s[:5] = rng.integers(0, 4000, (5, h, w))
        s[5] = rng.choice(days, (h, w))
        s[6] = rng.choice(quals, (h, w))
        return s

    b = write_other_zone_tile(tmp_path, "B", noisy)
    data, _ = read(run(tmp_path, {"B": b}, tiles=("B",), mask=False))
    assert set(np.unique(data[5])) <= set(days.tolist())
    assert set(np.unique(data[6])) <= set(quals.tolist())
    assert data[:5].min() >= 0 and data[:5].max() <= 4000  # bilinear never leaves the input range


def test_target_zone_tile_wins_ties_against_resampled_tile(tmp_path):
    a, sa, _ = write_tile(tmp_path, "Z", -20, W + 20, 100, 1, quality=1)  # sorts after B alphabetically
    b = write_other_zone_tile(tmp_path, "B", flat(200, 2, 1))  # same quality
    res = run(tmp_path, {"Z": a, "B": b}, tiles=("B", "Z"), mask=False)
    data, _ = read(res)
    assert np.all(data[0] == 100) and np.all(data[5] == 1)
    assert res.stats["tiles"]["B"]["pixels_won"] == 0
    assert res.stats["tiles"]["Z"]["pixels_won"] == H * W


def test_resampled_tile_still_wins_with_better_quality(tmp_path):
    a, *_ = write_tile(tmp_path, "A", -20, W + 20, 100, 1, quality=1)
    b = write_other_zone_tile(tmp_path, "B", flat(200, 2, 0))
    data, _ = read(run(tmp_path, {"A": a, "B": b}, mask=False))
    assert np.all(data[0] == 200) and np.all(data[6] == 0)


def test_cross_zone_stats_count_only_pixels_inside_polygon(tmp_path):
    inside = polygon_mask(POLY, TRANSFORM, H, W)
    b = write_other_zone_tile(tmp_path, "B", flat(200, 2, 0))
    qa_full = np.zeros((H + 40, W + 40), dtype=np.uint8)
    qa_full[20:20 + H, 20:20 + W] = np.where(inside, 1, 2)  # A: fallback inside, nodata outside
    a, *_ = write_tile(tmp_path, "A", -20, W + 20, 100, 1, quality=qa_full)
    res = run(tmp_path, {"A": a, "B": b})
    # B (clean) beats A everywhere; the stats are over the polygon pixels only
    assert res.stats["pct_clean"] == pytest.approx(100, abs=1e-2)
    assert res.stats["pixels_in_polygon"] == int(inside.sum())


def test_unaligned_tile_is_rejected(tmp_path):
    stack = np.ones((7, 50, 50), dtype=np.int16)
    p = tmp_path / "A.tif"
    _write_cog(p, stack, Affine(10, 0, TRANSFORM.c + 3.5, 0, -10, TRANSFORM.f), CRS.from_epsg(EPSG))
    with pytest.raises(MosaicError, match="aligned"):
        run(tmp_path, {"A": p}, tiles=("A",))


# ---- reading composites in place ---------------------------------------------------------------

@pytest.fixture
def sources_spy(monkeypatch, tmp_path):
    """``window_sources`` whose in-place sources cannot be opened (like a failed S3 read); records ``in_place``."""
    import landcover.mosaic as M
    from contextlib import contextmanager
    real, calls = M.window_sources, []

    @contextmanager
    def spy(refs, in_place):
        calls.append(in_place)
        if in_place:
            yield [str(tmp_path / "unreadable" / f"{i}.tif") for i, _ in enumerate(refs)]
        else:
            with real(refs, False) as srcs:
                yield srcs
    monkeypatch.setattr(M, "window_sources", spy)
    return calls


def test_failed_in_place_read_falls_back_to_whole_composites(two_tiles, sources_spy, caplog):
    tmp, paths, *_ = two_tiles
    with caplog.at_level("WARNING", logger="landcover.mosaic"):
        res = run(tmp, paths)
    assert sources_spy == [True, False]
    assert "downloading the whole composites" in caplog.text
    assert read(res)[0].shape == (7, H, W)


def test_large_areas_download_whole_composites(two_tiles, sources_spy, monkeypatch):
    import landcover.mosaic as M
    monkeypatch.setattr(M, "IN_PLACE_MAX_PX", H * W - 1)
    tmp, paths, *_ = two_tiles
    run(tmp, paths)
    assert sources_spy == [False]


# ---- --download --------------------------------------------------------------------------------

def test_download_only_requests_missing_tile_months():
    grid = (GridTile("T1", EPSG, box(33.0, 31.0, 34.0, 32.0)),)
    plan = build_plan(Aoi(AOI), "2024-03", 1, start="2024-01", grid=grid,
                      is_cached=lambda t, y, m: m == 2)
    calls = []
    n = download_missing(plan, None, "prof", runner=lambda tiles, y, months, prof: calls.append((tiles, y, months, prof)))
    assert calls == [(["T1"], 2024, [1, 3], "prof")]
    assert n == 2


def test_download_skips_future_and_cached():
    grid = (GridTile("T1", EPSG, box(33.0, 31.0, 34.0, 32.0)),)
    from datetime import date
    plan = build_plan(Aoi(AOI), "2024-03", 1, start="2024-01", grid=grid, today=date(2024, 2, 10),
                      is_cached=lambda t, y, m: m == 1)
    calls = []
    download_missing(plan, None, runner=lambda *a: calls.append(a))
    assert calls == [(["T1"], 2024, [2], None)]
