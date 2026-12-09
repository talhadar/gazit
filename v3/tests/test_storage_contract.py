"""Backend contract suite: identical behaviour on the local backend and (moto-mocked) S3."""
import boto3
import pytest
import yaml
from moto import mock_aws

from landcover_v3.storage import KINDS, load_storage

BUCKET = "contract-bucket"


@pytest.fixture(params=["local", "s3"])
def cfg(request, tmp_path, monkeypatch):
    if request.param == "local":
        backend = {"type": "local", "root": "store"}
        yield _load(tmp_path, backend)
        return
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=BUCKET)
        yield _load(tmp_path, {"type": "s3", "bucket": BUCKET, "prefix": "pfx"})


def _load(tmp_path, backend):
    path = tmp_path / "storage.yaml"
    path.write_text(yaml.safe_dump({"backends": {"b": backend},
                                    "artifacts": {k: "b" for k in KINDS}}))
    return load_storage(path)


def test_head_present_and_missing(cfg):
    ref = cfg.ref("runs", "r/a.txt")
    assert ref.stat() is None and not ref.exists()
    ref.write_text("hello")
    info = ref.stat()
    assert info is not None and info.size == 5 and info.etag
    assert ref.exists()


def test_roundtrip_small_and_multipart_sized(cfg):
    small = cfg.ref("composites", "T/small.bin")
    big = cfg.ref("composites", "T/big.bin")
    big_data = bytes(range(256)) * (20 * 1024 * 4)  # 20 MiB -> multipart on S3
    with small.write() as p:
        p.write_bytes(b"abc")
    with big.write() as p:
        p.write_bytes(big_data)
    with small.read() as p:
        assert p.read_bytes() == b"abc"
    with big.read() as p:
        assert p.read_bytes() == big_data
    assert big.stat().size == len(big_data)


def test_overwrite(cfg):
    ref = cfg.ref("jobs", "j/job.json")
    ref.write_json({"v": 1})
    ref.write_json({"v": 2})
    assert ref.read_json() == {"v": 2}


def test_write_publishes_only_on_success(cfg):
    ref = cfg.ref("runs", "r/model.txt")
    with pytest.raises(RuntimeError):
        with ref.write() as p:
            p.write_text("partial")
            raise RuntimeError("boom")
    assert not ref.exists()
    assert ref.parent.list().objects == ()


def test_put_if_absent_success_and_conflict(cfg):
    ref = cfg.ref("runs", "r/.claim")
    assert ref.put_if_absent(b"1") is True
    assert ref.put_if_absent(b"2") is False
    assert ref.read_text() == "1"


def test_list_without_and_with_delimiter(cfg):
    for k in ("p/a.txt", "p/sub/b.txt", "p/sub/c.txt", "q.txt"):
        cfg.ref("predictions", k).write_text("x")
    root = cfg.ref("predictions", "p")
    assert sorted(r.key for r in root.list().objects) == ["p/a.txt", "p/sub/b.txt", "p/sub/c.txt"]
    d = root.list(delimiter=True)
    assert [r.key for r in d.objects] == ["p/a.txt"]
    assert [r.key for r in d.prefixes] == ["p/sub"]
    assert cfg.ref("predictions", "nothing").list().objects == ()
    top = cfg.ref("predictions").list(delimiter=True)
    assert [r.key for r in top.objects] == ["q.txt"] and [r.key for r in top.prefixes] == ["p"]


def test_list_does_not_match_sibling_name_prefixes(cfg):
    cfg.ref("predictions", "run1/a.txt").write_text("x")
    cfg.ref("predictions", "run10/a.txt").write_text("x")
    assert [r.key for r in cfg.ref("predictions", "run1").list().objects] == ["run1/a.txt"]


def test_delete_existing_and_missing(cfg):
    ref = cfg.ref("runs", "r/x.txt")
    ref.write_text("x")
    assert ref.delete() is True
    assert not ref.exists()
    assert ref.delete() is False


def test_folders_are_not_objects(cfg):
    cfg.ref("runs", "r1/model.txt").write_text("x")
    folder = cfg.ref("runs", "r1")
    assert not folder.exists()
    assert folder.delete() is False
    assert cfg.ref("runs", "r1/model.txt").exists()


def test_reading_missing_raises_identically(cfg):
    with pytest.raises(FileNotFoundError):
        with cfg.ref("labels", "nope.tif").read():
            pass
    with pytest.raises(FileNotFoundError):
        cfg.ref("labels", "nope.json").read_json()


def test_uri_is_readable(cfg):
    uri = cfg.ref("labels", "T/l.tif").uri
    assert uri.endswith("/labels/T/l.tif")
    assert uri.startswith(("file://", "s3://"))
