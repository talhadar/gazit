"""Local cache for S3 reads (moto-backed)."""
import multiprocessing as mp
import threading
import time
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from landcover.storage import Cache, S3Backend
from landcover.storage.backends import ObjectInfo


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="cache-bucket")
        calls = {"HeadObject": 0, "GetObject": 0}
        for op in calls:
            client.meta.events.register(f"before-call.s3.{op}",
                                        lambda op=op, **kw: calls.__setitem__(op, calls[op] + 1))
        yield client, calls


def mk(client, tmp_path, max_gb=50):
    cache = Cache(tmp_path / "cache", max_gb)
    return S3Backend(client, "cache-bucket", "p", cache=cache), cache


def test_unchanged_object_is_not_redownloaded_but_changed_one_is(s3, tmp_path):
    client, calls = s3
    be, cache = mk(client, tmp_path)
    client.put_object(Bucket="cache-bucket", Key="p/a.tif", Body=b"one")
    assert cache.ensure(be, "a.tif").read_bytes() == b"one"
    assert cache.ensure(be, "a.tif").read_bytes() == b"one"
    assert calls["GetObject"] == 1
    client.put_object(Bucket="cache-bucket", Key="p/a.tif", Body=b"two!")
    assert cache.ensure(be, "a.tif").read_bytes() == b"two!"
    assert calls["GetObject"] == 2


def test_same_size_change_is_detected_by_etag(s3, tmp_path):
    client, calls = s3
    be, cache = mk(client, tmp_path)
    client.put_object(Bucket="cache-bucket", Key="p/a", Body=b"aaa")
    cache.ensure(be, "a")
    client.put_object(Bucket="cache-bucket", Key="p/a", Body=b"bbb")
    assert cache.ensure(be, "a").read_bytes() == b"bbb"


def test_missing_object_raises(s3, tmp_path):
    be, cache = mk(s3[0], tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.ensure(be, "nope")


def test_large_downloads_log_start_progress_and_end(s3, tmp_path, monkeypatch, caplog):
    from landcover.storage import backends
    monkeypatch.setattr(backends, "LOG_DOWNLOADS_FROM_BYTES", 1000)
    monkeypatch.setattr(backends, "PROGRESS_STEP_PCT", 25)
    client, _ = s3
    be, cache = mk(client, tmp_path)
    client.put_object(Bucket="cache-bucket", Key="p/big.tif", Body=b"x" * 4000)
    client.put_object(Bucket="cache-bucket", Key="p/small.json", Body=b"{}")
    with caplog.at_level("INFO", logger="landcover.storage"):
        cache.ensure(be, "small.json")
        assert not caplog.records
        cache.ensure(be, "big.tif")
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0].startswith("fetch s3://cache-bucket/p/big.tif (")
    assert lines[-1].startswith("fetched big.tif in ")
    assert all(" big.tif " in m and "%" in m for m in lines[1:-1])


def test_validation_memoised_within_stage(s3, tmp_path):
    client, calls = s3
    be, cache = mk(client, tmp_path)
    client.put_object(Bucket="cache-bucket", Key="p/a", Body=b"x")
    cache.ensure(be, "a")
    calls["HeadObject"] = 0
    with cache.stage():
        for _ in range(5):
            cache.ensure(be, "a")
    assert calls["HeadObject"] == 1
    for _ in range(3):  # outside a stage every call revalidates
        cache.ensure(be, "a")
    assert calls["HeadObject"] == 4


def test_ref_read_uses_cache(s3, tmp_path):
    from landcover.storage import Ref
    client, calls = s3
    be, _ = mk(client, tmp_path)
    client.put_object(Bucket="cache-bucket", Key="p/d/x.txt", Body=b"hi")
    ref = Ref(be, "d/x.txt")
    for _ in range(2):
        with ref.read() as p:
            assert p.read_text() == "hi" and p.name == "x.txt"
    assert calls["GetObject"] == 1


def test_write_populates_cache(s3, tmp_path):
    from landcover.storage import Ref
    client, calls = s3
    be, cache = mk(client, tmp_path)
    ref = Ref(be, "w.txt")
    ref.write_text("fresh")
    assert ref.read_text() == "fresh"
    assert calls["GetObject"] == 0
    ref.write_text("newer")  # overwrite replaces the cached copy
    assert ref.read_text() == "newer"
    assert calls["GetObject"] == 0


def test_lru_eviction_to_limit(s3, tmp_path):
    client, _ = s3
    be, cache = mk(client, tmp_path)
    cache.max_bytes = 25
    for k in "abc":
        client.put_object(Bucket="cache-bucket", Key=f"p/{k}", Body=k.encode() * 10)
    pa = cache.ensure(be, "a"); time.sleep(0.02)
    pb = cache.ensure(be, "b"); time.sleep(0.02)
    cache.ensure(be, "a"); time.sleep(0.02)  # a is now more recent than b
    pc = cache.ensure(be, "c")
    assert pa.exists() and pc.exists() and not pb.exists()


def test_pinned_files_are_never_evicted(s3, tmp_path):
    client, _ = s3
    be, cache = mk(client, tmp_path)
    cache.max_bytes = 5
    for k in "ab":
        client.put_object(Bucket="cache-bucket", Key=f"p/{k}", Body=k.encode() * 10)
    with cache.open(be, "a") as pa:
        cache.ensure(be, "b")
        assert pa.exists()
    cache.evict()  # unpinned now: back under the limit
    assert not pa.exists()


def test_concurrent_threads_download_once_and_never_see_partial(s3, tmp_path):
    client, calls = s3
    be, cache = mk(client, tmp_path)
    body = b"z" * 2_000_000
    client.put_object(Bucket="cache-bucket", Key="p/big", Body=body)
    out, errs = [], []

    def go():
        try:
            with cache.open(be, "big") as p:
                out.append(p.read_bytes() == body)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and all(out) and len(out) == 8
    assert calls["GetObject"] == 1


class _SlowBackend:
    """Counts downloads in a file so separate processes can be compared."""
    def __init__(self, log): self.log = log
    def uri(self, key): return f"fake://{key}"
    def head(self, key): return ObjectInfo(1000, "e1")
    def download(self, key, dest, size=None):
        with open(self.log, "a") as f:
            f.write("d\n")
        with open(dest, "wb") as f:
            f.write(b"x" * 500)
            f.flush()
            time.sleep(0.3)
            f.write(b"x" * 500)


def _proc(root, log, q):
    p = Cache(root).ensure(_SlowBackend(log), "k")
    q.put(p.stat().st_size)


def test_concurrent_processes_download_once(tmp_path):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    log = tmp_path / "log"
    ps = [ctx.Process(target=_proc, args=(tmp_path / "c", str(log), q)) for _ in range(4)]
    [p.start() for p in ps]; [p.join(30) for p in ps]
    assert [q.get(timeout=5) for _ in ps] == [1000] * 4
    assert log.read_text().count("d") == 1
