import io
from pathlib import Path
from threading import Barrier, Event, Lock, get_ident

import numpy as np
import pytest
from tests.conftest import local
import rasterio
from rasterio.transform import from_origin

from landcover import composite_io
from landcover.composite_io import BANDS, BAND_NAMES, BandProgress, _FetchTiming, boa_offset, build_month
from landcover.config import load_config
from landcover.paths import composite_path
from landcover.s3fetch import Fetched, S3Fetcher
from landcover.search import Scene

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
H20 = 4


def _write(path, arr, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=arr.dtype, crs="EPSG:32636", transform=from_origin(500000, 3500000, res, res)) as d:
        d.write(arr, 1)


class DirFetcher:
    """Serves pre-made local files; records which (product, band) were requested."""
    def __init__(self, root, sizes=None): self.root, self.calls, self.sizes = root, [], sizes or {}
    def fetch(self, pid, band, href):
        self.calls.append((pid, band))
        return Fetched(self.root / pid / f"{band}.tif", self.sizes.get(band, 0))


def make_scene(root, pid, day, scl_val, dn, baseline="05.00"):
    _write(root / pid / "SCL.tif", np.full((H20, H20), scl_val, np.uint8), 20)
    for b in ("B02", "B03", "B04", "B08"):
        _write(root / pid / f"{b}.tif", np.full((2 * H20, 2 * H20), dn, np.uint16), 10)
    _write(root / pid / "B11.tif", np.full((H20, H20), dn, np.uint16), 20)
    return Scene("36RUV", f"2021-03-{day:02d}T08:00:00Z", pid, baseline, 0.0, 1,
                 {b: "s3://x/" + b for b in ("B02", "B03", "B04", "B08", "B11", "SCL")})


@pytest.fixture
def data(tmp_path, monkeypatch):
    return tmp_path


def test_boa_offset_by_baseline():
    assert boa_offset("05.00") == 1000 and boa_offset("04.00") == 1000
    assert boa_offset("03.01") == 0 and boa_offset("02.14") == 0


@pytest.mark.parametrize("cog_threads", (None, 4))
def test_build_month_cog_and_lazy_download(data, monkeypatch, cog_threads):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]
    f = DirFetcher(src)
    open_raster = rasterio.open
    encoder_threads = []

    def capture_open(*args, **kwargs):
        if kwargs.get("driver") == "COG":
            encoder_threads.append(kwargs.get("num_threads"))
        return open_raster(*args, **kwargs)

    monkeypatch.setattr(rasterio, "open", capture_open)
    out = build_month("36RUV", 2021, 3, scenes, f, CFG, cog_threads=cog_threads)
    assert encoder_threads == [cog_threads]
    # B adds no pixels: its reflectance bands must never be fetched
    assert ("A", "B02") in f.calls and ("B", "SCL") in f.calls
    assert not any(p == "B" and b != "SCL" for p, b in f.calls)
    with rasterio.open(local(out)) as ds:
        assert ds.count == 7 and ds.dtypes[0] == "int16" and ds.shape == (2 * H20, 2 * H20)
        assert ds.transform.a == 10 and list(ds.descriptions) == BAND_NAMES
        assert ds.compression.name == "deflate"
        a = ds.read()
    assert (a[0] == 2000).all() and (a[4] == 2000).all()  # offset applied, B11 resampled
    assert (a[5] == 3).all() and (a[6] == 0).all()
    stats = out.with_suffix(".stats.json").read_text()
    assert '"scenes_used": 1' in stats and '"pct_clean": 100.0' in stats


def test_old_baseline_no_offset(data):
    src = data / "src"
    out = build_month("36RUV", 2021, 3, [make_scene(src, "A", 3, 4, 3000, "03.00")], DirFetcher(src), CFG)
    with rasterio.open(local(out)) as ds:
        assert (ds.read(1) == 3000).all()


def test_rerun_is_noop(data):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000)]
    build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG)
    f = DirFetcher(src)
    build_month("36RUV", 2021, 3, scenes, f, CFG)
    assert f.calls == []


def test_cloud_filled_from_second_scene(data):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 9, 3000), make_scene(src, "B", 8, 4, 5000)]
    out = build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG)
    with rasterio.open(local(out)) as ds:
        a = ds.read()
    assert (a[0] == 4000).all() and (a[5] == 8).all()


class FakeS3:
    def __init__(self, blob): self.blob, self.fail_after = blob, None
    def head_object(self, Bucket, Key): return {"ContentLength": len(self.blob)}
    def get_object(self, Bucket, Key, Range=None):
        start = int(Range.split("=")[1].rstrip("-")) if Range else 0
        data = self.blob[start:]
        if self.fail_after is not None:
            data = data[: self.fail_after]
        return {"Body": io.BytesIO(data)}


def test_fetch_resume_and_noop(data):
    blob = bytes(range(256)) * 10
    s3 = FakeS3(blob)
    fx = S3Fetcher(client=s3)
    s3.fail_after = 1000  # connection drops: truncated body
    with pytest.raises(IOError):
        fx.fetch("P", "B02", "s3://eodata/k")
    s3.fail_after = None
    p, nbytes = fx.fetch("P", "B02", "s3://eodata/k")  # resumes from the .part file
    assert p.read_bytes() == blob
    assert nbytes == len(blob) - 1000  # only the remainder
    s3.get_object = lambda **k: pytest.fail("should not re-download")
    assert fx.fetch("P", "B02", "s3://eodata/k") == (p, 0)  # cached: nothing transferred


def test_fetch_fresh_reports_full_size(data):
    blob = bytes(range(256)) * 10
    p, nbytes = S3Fetcher(client=FakeS3(blob)).fetch("Q", "B02", "s3://eodata/k")
    assert nbytes == len(blob) and p.read_bytes() == blob


def test_raw_cache_removed_after_composite(data):
    from landcover.paths import raw_dir
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]

    class CachingFetcher(DirFetcher):
        def fetch(self, pid, band, href):
            p = raw_dir() / pid / f"{band}.jp2"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 10)
            return super().fetch(pid, band, href)

    build_month("36RUV", 2021, 3, scenes, CachingFetcher(src), CFG)
    assert not (raw_dir() / "A").exists() and not (raw_dir() / "B").exists()


def test_keep_raw_and_rerun_cleanup(data):
    from landcover.paths import raw_dir
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000)]
    (raw_dir() / "A").mkdir(parents=True)
    (raw_dir() / "A" / "B02.jp2").write_bytes(b"x")
    build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG, keep_raw=True)
    assert (raw_dir() / "A" / "B02.jp2").exists()
    build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG)  # rerun clears leftovers
    assert not (raw_dir() / "A").exists()


def test_window_crops_output_only(data):
    from landcover.paths import composite_path
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000)]
    f = DirFetcher(src)
    out = build_month("36RUV", 2021, 3, scenes, f, CFG, window=(2, 1, 3, 4))
    assert out == composite_path("36RUV", 2021, 3, (2, 1, 3, 4)) and out != composite_path("36RUV", 2021, 3)
    assert not composite_path("36RUV", 2021, 3).exists()   # full composite not written
    assert ("A", "B02") in f.calls                          # whole scene was still read
    with rasterio.open(local(out)) as ds:
        assert ds.shape == (4, 3) and ds.transform.c == 500000 + 2 * 10 and ds.transform.f == 3500000 - 1 * 10
    assert '"pct_clean": 100.0' in out.with_suffix(".stats.json").read_text()


def test_window_outside_tile_errors(data):
    src = data / "src"
    with pytest.raises(ValueError, match="does not intersect"):
        build_month("36RUV", 2021, 3, [make_scene(src, "A", 3, 4, 3000)], DirFetcher(src), CFG,
                    window=(100, 100, 5, 5))


def test_crop_existing_composite(data):
    from landcover.crop import crop_composite
    src = data / "src"
    full = build_month("36RUV", 2021, 3, [make_scene(src, "A", 3, 4, 3000)], DirFetcher(src), CFG)
    out = crop_composite(full, (2, 1, 100, 4))   # clipped to the 8-px-wide tile
    assert out.name == "36RUV_202103_win2_1_6x4.tif"
    with rasterio.open(local(out)) as ds, rasterio.open(local(full)) as f:
        assert ds.shape == (4, 6) and list(ds.descriptions) == BAND_NAMES
        assert (ds.read() == f.read(window=((1, 5), (2, 8)))).all()
        assert ds.transform.c == f.transform.c + 20 and ds.transform.f == f.transform.f - 10
    assert '"scenes_used": 1' in out.with_suffix(".stats.json").read_text()


class CachingFetcher(DirFetcher):
    """Mirrors each fetched file into the raw cache and records what exists after each fetch."""
    def fetch(self, pid, band, href):
        from landcover.paths import raw_dir
        p = raw_dir() / pid / f"{band}.jp2"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
        self.last = p
        return super().fetch(pid, band, href)


def test_streaming_first_clean_scene_fetches_only_its_bands(data):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000),
              make_scene(src, "C", 9, 4, 6000)]
    f = DirFetcher(src)
    progress: list[BandProgress] = []
    build_month("36RUV", 2021, 3, scenes, f, CFG, on_bands=progress.append)
    assert {b for p, b in f.calls if p == "A"} == {"SCL", "B02", "B03", "B04", "B08", "B11"}
    for p in ("B", "C"):
        assert [b for q, b in f.calls if q == p] == ["SCL"]
    assert progress == (
        [BandProgress(ready, 3, True) for ready in range(4)]
        + [BandProgress(ready, 8, False) for ready in range(3, 9)]
    )


def test_fetch_timing_counts_overlapping_wall_time_once():
    timing = _FetchTiming(intervals=[(0.0, 4.0), (1.0, 3.0), (4.0, 5.0), (8.0, 9.0)])
    assert timing.active_time_and_peak() == (6.0, 2)


def test_band_timing_separates_fetch_reads_and_pixel_assembly(data, monkeypatch, caplog):
    src = data / "src"
    scene = make_scene(src, "A", 3, 4, 5000)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def delayed(fn, seconds):
        def call(*args, **kwargs):
            advance(seconds)
            return fn(*args, **kwargs)
        return call

    class TimedFetcher(DirFetcher):
        def fetch(self, pid, band, href):
            advance(11 if band == "SCL" else 2)
            return super().fetch(pid, band, href)

    open_raster = rasterio.open

    def timed_open(path, *args, **kwargs):
        if Path(path).stem in BANDS:
            advance(3)
        return open_raster(path, *args, **kwargs)

    monkeypatch.setattr(composite_io, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(rasterio, "open", timed_open)
    monkeypatch.setattr(np, "clip", delayed(np.clip, 1))
    monkeypatch.setattr(composite_io, "apply_plan", delayed(composite_io.apply_plan, 7))
    monkeypatch.setattr(composite_io, "cleanup_raw", delayed(composite_io.cleanup_raw, 4))
    monkeypatch.setattr(composite_io, "composite_stats", delayed(composite_io.composite_stats, 5))
    caplog.set_level("INFO", logger="landcover.composite")

    build_month("36RUV", 2021, 3, [scene], TimedFetcher(src), CFG)

    summary = next(message for message in caplog.messages if " timing:" in message and "workers=" in message)
    assert "bands_and_compose=46.00s" in summary and "fetch_wait=21.00s" in summary
    details = next(message for message in caplog.messages if " band timing:" in message)
    assert details.split("band timing: ", 1)[1] == (
        "fetch_wait=10.00s read_resample=15.00s normalize=5.00s "
        "pixel_apply=7.00s raw_cleanup=4.00s stats=5.00s other=0.00s"
    )


def test_parallel_fetch_is_bounded_and_preserves_scene_and_band_order(data, caplog):
    src = data / "src"
    scenes = [make_scene(src, pid, day, 9 if pid == "A" else 4, 5000)
              for pid, day in zip("ABCDE", (3, 8, 9, 10, 11))]
    _write(src / "B" / "B02.tif", np.full((2 * H20, 2 * H20), 4500, np.uint16), 10)
    barriers = {scl: Barrier(4, timeout=10) for scl in (True, False)}
    release_first = {scl: Event() for scl in barriers}
    started = {scl: 0 for scl in barriers}
    active = {scl: 0 for scl in barriers}
    peak = {scl: 0 for scl in barriers}
    lock = Lock()

    class ParallelFetcher(DirFetcher):
        def fetch(self, pid, band, href):
            scl = band == "SCL"
            with lock:
                started[scl] += 1
                first_wave = started[scl] <= 4
                active[scl] += 1
                peak[scl] = max(peak[scl], active[scl])
            try:
                if first_wave:
                    barriers[scl].wait()
                if (scl and pid == "A") or band == "B02":
                    assert release_first[scl].wait(timeout=10)
                return super().fetch(pid, band, href)
            finally:
                with lock:
                    active[scl] -= 1

    caller = get_ident()
    progress = []

    def report(bands: BandProgress) -> None:
        assert get_ident() == caller
        progress.append(bands)
        if bands.ready == (1 if bands.scl_only else len(scenes) + 1):
            release_first[bands.scl_only].set()

    caplog.set_level("INFO", logger="landcover.composite")
    fetcher = ParallelFetcher(src, sizes=dict.fromkeys(["SCL", *BANDS], 1_000_000))
    out = build_month("36RUV", 2021, 3, scenes, fetcher, CFG, on_bands=report, download_workers=4)
    assert peak == {True: 4, False: 4}
    assert {pid for pid, band in fetcher.calls if band != "SCL"} == {"B"}
    assert progress[-1] == BandProgress(10, 10, False)
    timing_line = next(message for message in caplog.messages if "timing:" in message)
    assert "workers=4" in timing_line and "peak_fetches=4" in timing_line
    assert "COG_encode=" in timing_line and "COG_publish=" in timing_line
    assert "CDSE-to-cache=n/a" not in timing_line
    with rasterio.open(local(out)) as ds:
        assert (ds.read(1) == 3500).all()
        assert (ds.read(2) == 4000).all()
        assert (ds.read(6) == 8).all()


def test_parallel_fetch_failure_leaves_composite_unpublished(data):
    src = data / "src"
    scene = make_scene(src, "A", 3, 4, 5000)

    class FailingFetcher(DirFetcher):
        def fetch(self, pid, band, href):
            if band == "B04":
                raise OSError("test band transfer failed")
            return super().fetch(pid, band, href)

    with pytest.raises(OSError, match="test band transfer failed"):
        build_month("36RUV", 2021, 3, [scene], FailingFetcher(src), CFG, download_workers=4)
    assert not composite_path("36RUV", 2021, 3).exists()


def test_swath_edge_does_not_fetch_noncontributing_bands(data):
    src = data / "src"
    scenes = []
    for pid, day in (("A", 3), ("B", 8)):
        sc = make_scene(src, pid, day, 4, 3000)
        scl = np.full((H20, H20), 4, np.uint8)
        scl[:, 2:] = 0  # right half is nodata in every acquisition
        _write(src / pid / "SCL.tif", scl, 20)
        scenes.append(sc)
    f = DirFetcher(src)
    out = build_month("36RUV", 2021, 3, scenes, f, CFG)
    assert not any(p == "B" and b != "SCL" for p, b in f.calls)
    assert '"pct_nodata": 50.0' in out.with_suffix(".stats.json").read_text()


def test_each_product_dir_deleted_right_after_apply(data, monkeypatch):
    from landcover import composite_io
    from landcover.paths import raw_dir
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]
    scl = np.full((H20, H20), 4, np.uint8)
    scl[:, 3:] = 9  # dilated cloud covers cols 1-3; A keeps col 0, B fills the rest
    _write(src / "A" / "SCL.tif", scl, 20)
    seen = []
    orig = composite_io.cleanup_raw
    def spy(ss):
        seen.append([(s.product_id, (raw_dir() / s.product_id).exists()) for s in ss])
        return orig(ss)
    monkeypatch.setattr(composite_io, "cleanup_raw", spy)
    f = CachingFetcher(src)
    build_month("36RUV", 2021, 3, scenes, f, CFG)
    # per-acquisition hook ran for A then B while their dirs still existed, then dirs were gone
    assert seen[0] == [("A", True)] and seen[1] == [("B", True)]
    assert not (raw_dir() / "A").exists() and not (raw_dir() / "B").exists()


def test_scl_deleted_once_read_and_kept_with_keep_raw(data):
    from landcover.paths import raw_dir
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]

    class SclSpy(CachingFetcher):
        def fetch(self, pid, band, href):
            out = super().fetch(pid, band, href)
            if band == "SCL":
                # earlier SCLs must already be gone when the next one is fetched
                self.scl_on_disk = [q for q in ("A", "B") if (raw_dir() / q / "SCL.jp2").exists()]
            return out
    f = SclSpy(src)
    build_month("36RUV", 2021, 3, scenes, f, CFG, keep_raw=True)
    assert (raw_dir() / "A" / "SCL.jp2").exists() and (raw_dir() / "A" / "B02.jp2").exists()
    assert (raw_dir() / "B" / "SCL.jp2").exists()
    assert (src / "A" / "SCL.tif").exists()  # foreign source files are never deleted


def test_scl_files_deleted_without_keep_raw(data):
    from landcover.paths import raw_dir
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]

    class RawFetcher:
        """Returns paths inside the raw cache so deletion is observable."""
        def fetch(self, pid, band, href):
            dest = raw_dir() / pid / f"{band}.tif"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((src / pid / f"{band}.tif").read_bytes())
            return Fetched(dest, 0)
    build_month("36RUV", 2021, 3, scenes, RawFetcher(), CFG)
    assert not (raw_dir() / "A").exists() and not (raw_dir() / "B").exists()


def test_streaming_matches_composite_values(data):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 9, 3000), make_scene(src, "B", 8, 4, 5000)]
    out = build_month("36RUV", 2021, 3, scenes, CachingFetcher(src), CFG)
    with rasterio.open(local(out)) as ds:
        a = ds.read()
    assert (a[0] == 4000).all() and (a[5] == 8).all() and (a[6] == 0).all()


def test_no_scenes_month_returns_none(data):
    assert build_month("36RUV", 2021, 4, [make_scene(data / "src", "A", 3, 4, 3000)],
                       DirFetcher(data / "src"), CFG) is None


def test_window_planning_ignores_clouds_outside_window(data):
    src = data / "src"
    a = make_scene(src, "A", 3, 4, 3000)
    scl = np.full((H20, H20), 4, np.uint8)
    scl[:, :1] = 9  # cloud only on the left of the tile
    _write(src / "A" / "SCL.tif", scl, 20)
    b = make_scene(src, "B", 8, 4, 5000)
    f = DirFetcher(src)
    build_month("36RUV", 2021, 3, [a, b], f, CFG, window=(6, 0, 2, 8))
    assert ("A", "B02") in f.calls and not any(p == "B" and bd != "SCL" for p, bd in f.calls)
    f2 = DirFetcher(src)
    build_month("36RUV", 2021, 3, [a, b], f2, CFG)   # full tile does need B
    assert ("B", "B02") in f2.calls


def test_stats_report_downloads_and_skips(data):
    import json
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000),
              make_scene(src, "C", 9, 4, 6000)]
    # 1 MB per SCL, 2 MB per band; only A's five bands are fetched
    f = DirFetcher(src, sizes={"SCL": 1_000_000, **{b: 2_000_000 for b in ("B02", "B03", "B04", "B08", "B11")}})
    out = build_month("36RUV", 2021, 3, scenes, f, CFG)
    st = json.loads(out.with_suffix(".stats.json").read_text())
    assert (st["scenes_downloaded"], st["scenes_skipped"]) == (1, 2)
    assert st["mb_downloaded"] == 3 * 1.0 + 5 * 2.0
    assert st["scenes_available"] == 3 and st["scenes_used"] == 1  # existing fields unchanged


def test_log_line_shows_skipped_and_mb(data, caplog):
    import logging
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]
    with caplog.at_level(logging.INFO, logger="landcover.composite"):
        build_month("36RUV", 2021, 3, scenes, DirFetcher(src, sizes={"SCL": 1_000_000}), CFG)
    line = next(r.getMessage() for r in caplog.records if "scenes used" in r.getMessage())
    assert "1 skipped" in line and "2 MB downloaded" in line


def test_interrupted_composite_leaves_no_output_and_resumes(data, monkeypatch):
    import landcover.composite_io as cio
    from landcover.paths import composite_path, composite_stats_path
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000)]
    real = cio._write_cog

    def crash(*a, **k):
        raise OSError("disk gone")
    monkeypatch.setattr(cio, "_write_cog", crash)
    with pytest.raises(OSError):
        build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG)
    assert not composite_path("36RUV", 2021, 3).exists()   # no partial composite is ever visible
    monkeypatch.setattr(cio, "_write_cog", real)
    out = build_month("36RUV", 2021, 3, scenes, DirFetcher(src), CFG)
    assert out.exists() and composite_stats_path("36RUV", 2021, 3).exists()
