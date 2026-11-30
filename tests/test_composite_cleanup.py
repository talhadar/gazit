import boto3
import pytest
import yaml
from moto import mock_aws

from landcover.composite_io import free_month_composites
from landcover.paths import composite_path, composite_stats_path
from landcover.storage import KINDS, STORAGE_ENV


def test_local_composite_deleted_but_stats_and_siblings_kept(tmp_path):
    tif = composite_path("36RUV", 2024, 1)
    tif.write_text("x" * 10)
    stats = composite_stats_path("36RUV", 2024, 1)
    stats.write_text("{}")
    png = tif.with_suffix(".png")
    png.write_text("png")
    other_month = composite_path("36RUV", 2024, 2)
    other_month.write_text("y")
    windowed = composite_path("36RUV", 2024, 1, (0, 0, 5, 5))
    windowed.write_text("w")

    gone = free_month_composites(["36RUV", "36RVV"], 2024, 1)   # 36RVV has no composite: ignored

    assert [(r.name, n, a) for r, n, a in gone] == [("36RUV_202401.tif", 10, "deleted")]
    assert not tif.exists()
    assert stats.exists() and png.exists() and other_month.exists() and windowed.exists()   # no sibling-glob
    assert free_month_composites(["36RUV"], 2024, 1) == []


@pytest.fixture
def s3_composites(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    cfg = {"backends": {"s3": {"type": "s3", "bucket": "comp-bucket", "prefix": "pfx"},
                        "local": {"type": "local", "root": "local"}},
           "artifacts": {**{k: "local" for k in KINDS}, "composites": "s3"},
           "cache_root": str(tmp_path / "cache")}
    path = tmp_path / "s3cfg" / "storage.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv(STORAGE_ENV, str(path))
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="comp-bucket")
        yield client


def test_s3_composite_is_evicted_from_cache_never_deleted(s3_composites):
    tif = composite_path("36RUV", 2024, 1)
    tif.write_text("x" * 10)
    with tif.read() as local:                       # cached copy exists
        assert local.exists()
    gone = free_month_composites(["36RUV"], 2024, 1)

    assert [(r.name, n, a) for r, n, a in gone] == [("36RUV_202401.tif", 10, "evicted")]
    assert tif.exists()                              # the S3 object is untouched
    assert free_month_composites(["36RUV"], 2024, 1) == []   # nothing cached any more
