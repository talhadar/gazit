"""Reading S3 composites in place (/vsis3) vs. from the local cache (moto-backed; GDAL is not called)."""
import boto3
import pytest
import rasterio
from moto import mock_aws

from landcover.storage import Cache, Ref, S3Backend
from landcover.storage.remote import window_sources


@pytest.fixture
def s3(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    ca = tmp_path / "corp-ca.pem"
    ca.write_text("x")
    monkeypatch.setenv("AWS_CA_BUNDLE", str(ca))
    with mock_aws():
        client = boto3.client("s3", region_name="il-central-1")
        client.create_bucket(Bucket="art", CreateBucketConfiguration={"LocationConstraint": "il-central-1"})
        client.put_object(Bucket="art", Key="pfx/composites/T/T_202401.tif", Body=b"tif")
        gets = []
        client.meta.events.register("before-call.s3.GetObject", lambda **kw: gets.append(1))
        be = S3Backend(client, "art", "pfx", cache=Cache(tmp_path / "cache"))
        yield Ref(be, "composites/T/T_202401.tif"), gets, str(ca)


def test_in_place_read_is_a_vsis3_path_with_gdal_settings_and_no_download(s3):
    ref, gets, ca = s3
    with window_sources([ref], in_place=True) as srcs:
        opts = rasterio.env.getenv()
    assert srcs == ["/vsis3/art/pfx/composites/T/T_202401.tif"]
    assert opts["GDAL_CURL_CA_BUNDLE"] == ca and opts["GDAL_HTTP_MULTIPLEX"] == "YES"
    assert not gets


def test_up_to_date_cached_copy_is_read_locally(s3):
    ref, gets, _ = s3
    ref.backend.cache.ensure(ref.backend, ref._full)
    with window_sources([ref], in_place=True) as srcs:
        assert srcs[0].read_bytes() == b"tif"
    assert len(gets) == 1


def test_without_in_place_the_object_is_downloaded(s3):
    ref, gets, _ = s3
    with window_sources([ref], in_place=False) as srcs:
        assert srcs[0].read_bytes() == b"tif"
    assert len(gets) == 1
