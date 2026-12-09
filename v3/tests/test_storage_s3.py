"""S3-specific behaviour: credential resolution, endpoints, s3:// location refs."""
import boto3
import pytest
import yaml
from moto import mock_aws

from landcover_v3.storage import KINDS, Ref, load_storage
from landcover_v3.storage.credentials import make_s3_client

S3_VARS = ("LANDCOVER_S3_ACCESS_KEY", "LANDCOVER_S3_SECRET_KEY", "LANDCOVER_S3_ENDPOINT_URL",
           "LANDCOVER_S3_REGION", "AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for v in S3_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "nocreds"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "noconfig"))
    monkeypatch.chdir(tmp_path)  # no stray .env


def _creds(client):
    return client._request_signer._credentials


def test_env_vars_win_over_profile(monkeypatch, tmp_path):
    f = tmp_path / "creds"
    f.write_text("[prof]\naws_access_key_id=PROFKEY\naws_secret_access_key=s\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(f))
    env = {"LANDCOVER_S3_ACCESS_KEY": "ENVKEY", "LANDCOVER_S3_SECRET_KEY": "s"}
    assert _creds(make_s3_client(profile="prof", env=env)).access_key == "ENVKEY"


def test_named_profile_used_without_env_vars(monkeypatch, tmp_path):
    f = tmp_path / "creds"
    f.write_text("[prof]\naws_access_key_id=PROFKEY\naws_secret_access_key=s\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(f))
    assert _creds(make_s3_client(profile="prof", env={})).access_key == "PROFKEY"


def test_default_chain_is_last_resort(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "CHAINKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    assert _creds(make_s3_client(env={})).access_key == "CHAINKEY"


def test_dotenv_file_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LANDCOVER_S3_ACCESS_KEY=DOTKEY\nLANDCOVER_S3_SECRET_KEY=s\n")
    assert _creds(make_s3_client()).access_key == "DOTKEY"


def test_cdse_credentials_are_not_used(monkeypatch):
    env = {"CDSE_S3_ACCESS_KEY": "CDSEKEY", "CDSE_S3_SECRET_KEY": "s"}
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "CHAINKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    assert _creds(make_s3_client(env=env)).access_key == "CHAINKEY"


def test_endpoint_and_region_from_spec_or_env():
    c = make_s3_client(endpoint_url="http://minio:9000", region="eu-west-1", env={})
    assert c.meta.endpoint_url == "http://minio:9000" and c.meta.region_name == "eu-west-1"
    c = make_s3_client(env={"LANDCOVER_S3_ENDPOINT_URL": "http://env:9000",
                            "LANDCOVER_S3_REGION": "eu-north-1"})
    assert c.meta.endpoint_url == "http://env:9000" and c.meta.region_name == "eu-north-1"
    # the spec beats the env
    c = make_s3_client(endpoint_url="http://spec:9000", env={"LANDCOVER_S3_ENDPOINT_URL": "http://env:9000"})
    assert c.meta.endpoint_url == "http://spec:9000"


def test_config_rejects_secrets_in_s3_spec(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({
        "backends": {"b": {"type": "s3", "bucket": "x", "secret_key": "nope"}},
        "artifacts": {k: "b" for k in KINDS}}))
    with pytest.raises(ValueError):
        load_storage(p)


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket="art")
        c.create_bucket(Bucket="other")
        yield c


def test_s3_location_ref_roundtrip_with_default_credentials(s3):
    ref = Ref.parse("s3://other/in/aoi.geojson")
    assert ref.uri == "s3://other/in/aoi.geojson"
    ref.write_text("{}")
    assert s3.get_object(Bucket="other", Key="in/aoi.geojson")["Body"].read() == b"{}"
    assert Ref.parse("s3://other/in/aoi.geojson").read_text() == "{}"


def test_s3_location_ref_uses_matching_configured_backend(s3, tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({
        "backends": {"b": {"type": "s3", "bucket": "art", "prefix": "pfx"}},
        "artifacts": {k: "b" for k in KINDS}}))
    cfg = load_storage(p)
    ref = Ref.parse("s3://art/pfx/runs/r1/m.txt", config=cfg)
    ref.write_text("m")
    assert cfg.ref("runs", "r1/m.txt").read_text() == "m"
    # a bucket with no configured backend still resolves via the default credentials
    Ref.parse("s3://other/x.txt", config=cfg).write_text("y")
    assert s3.get_object(Bucket="other", Key="x.txt")["Body"].read() == b"y"


def test_bad_s3_uri_rejected():
    with pytest.raises(ValueError):
        Ref.parse("s3://")
    with pytest.raises(ValueError):
        Ref.parse("s3://bucket/a/../b")
