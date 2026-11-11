import io
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from landcover.composite_io import BAND_NAMES, boa_offset, build_month
from landcover.config import load_config
from landcover.s3fetch import S3Fetcher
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
    def __init__(self, root): self.root, self.calls = root, []
    def fetch(self, pid, band, href):
        self.calls.append((pid, band))
        return self.root / pid / f"{band}.tif"


def make_scene(root, pid, day, scl_val, dn, baseline="05.00"):
    _write(root / pid / "SCL.tif", np.full((H20, H20), scl_val, np.uint8), 20)
    for b in ("B02", "B03", "B04", "B08"):
        _write(root / pid / f"{b}.tif", np.full((2 * H20, 2 * H20), dn, np.uint16), 10)
    _write(root / pid / "B11.tif", np.full((H20, H20), dn, np.uint16), 20)
    return Scene("36RUV", f"2021-03-{day:02d}T08:00:00Z", pid, baseline, 0.0, 1,
                 {b: "s3://x/" + b for b in ("B02", "B03", "B04", "B08", "B11", "SCL")})


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path / "data"))
    return tmp_path


def test_boa_offset_by_baseline():
    assert boa_offset("05.00") == 1000 and boa_offset("04.00") == 1000
    assert boa_offset("03.01") == 0 and boa_offset("02.14") == 0


def test_build_month_cog_and_lazy_download(data):
    src = data / "src"
    scenes = [make_scene(src, "A", 3, 4, 3000), make_scene(src, "B", 8, 4, 5000)]
    f = DirFetcher(src)
    out = build_month("36RUV", 2021, 3, scenes, f, CFG)
    # B adds no pixels: its reflectance bands must never be fetched
    assert ("A", "B02") in f.calls and ("B", "SCL") in f.calls
    assert not any(p == "B" and b != "SCL" for p, b in f.calls)
    with rasterio.open(out) as ds:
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
    with rasterio.open(out) as ds:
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
    with rasterio.open(out) as ds:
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
    p = fx.fetch("P", "B02", "s3://eodata/k")  # resumes from the .part file
    assert p.read_bytes() == blob
    s3.get_object = lambda **k: pytest.fail("should not re-download")
    assert fx.fetch("P", "B02", "s3://eodata/k") == p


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
    with rasterio.open(out) as ds:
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
    with rasterio.open(out) as ds, rasterio.open(full) as f:
        assert ds.shape == (4, 6) and list(ds.descriptions) == BAND_NAMES
        assert (ds.read() == f.read(window=((1, 5), (2, 8)))).all()
        assert ds.transform.c == f.transform.c + 20 and ds.transform.f == f.transform.f - 10
    assert '"scenes_used": 1' in out.with_suffix(".stats.json").read_text()
