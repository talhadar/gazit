"""Job store, results location and subprocess inheritance with the ``jobs`` kind (and results) on moto S3."""
import json
import os
from pathlib import Path

import boto3
import pytest
import yaml
from moto import mock_aws

from landcover.paths import location
from landcover.storage import KINDS, STORAGE_ENV
from landcover_ui import jobs as J
from landcover_ui.jobs import JobError, JobRunner, JobStore, child_env, validate_output_parent
from ui.tests.test_jobs import AOI, make_plan, new_job, seed_store

BUCKET = "ui-bucket"


@pytest.fixture
def s3(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    cfg = {"backends": {"s3": {"type": "s3", "bucket": BUCKET, "prefix": "pfx"},
                        "local": {"type": "local", "root": "local"}},
           "artifacts": {**{k: "local" for k in KINDS}, "jobs": "s3"},
           "cache_root": str(tmp_path / "cache")}
    path = tmp_path / "s3cfg" / "storage.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv(STORAGE_ENV, str(path))
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def keys(client, prefix=""):
    res = client.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
    return sorted(o["Key"] for o in res.get("Contents", []))


class WritingExecutor:
    """Stands in for the CLI: composites 'exist' via the runner hook; mosaic writes its outputs to --out-dir (path or URI)."""

    def __init__(self):
        self.out_dirs, self.envs = [], []

    def __call__(self, argv, log_path, cancel, prefix=None):
        args = argv[3:]
        opt = {a: args[i + 1] for i, a in enumerate(args) if a.startswith("--") and i + 1 < len(args)}
        with open(log_path, "ab") as fh:
            fh.write(f"fake {args[0]}\n".encode())
        if args[0] == "composite":
            return 0
        self.out_dirs.append(opt["--out-dir"])
        year, month = map(int, opt["--from"].split("-"))
        out = location(opt["--out-dir"])
        stem = f"{opt['--name']}_{year}{month:02d}"
        (out / f"{stem}.stats.json").write_json({"pct_clean": 98.0, "pct_fallback": 2.0, "pct_nodata": 0.0,
                                                 "pixels_in_polygon": 10})
        (out / f"{stem}_class.tif").write_text("x")
        (out / f"{stem}_quality.tif").write_text("x")
        return 0


def runner_for(store, ex):
    return JobRunner(store, executor=ex, composite_exists=lambda *a: True, composite_delete=lambda *a: [])


def test_job_metadata_lives_under_the_jobs_kind_on_s3(s3):
    store = JobStore()
    job = new_job(store)
    ks = keys(s3, "pfx/jobs/")
    assert f"pfx/jobs/{job['id']}/job.json" in ks and f"pfx/jobs/{job['id']}/aoi.geojson" in ks
    assert store.load(job["id"])["id"] == job["id"]
    assert [j["id"] for j in store.list()] == [job["id"]]


def test_results_on_an_s3_prefix_and_all_jobs_listed_regardless(s3, tmp_path):
    store = JobStore()
    ex = WritingExecutor()
    runner = runner_for(store, ex)
    on_s3 = new_job(store, name="remote", output_parent=f"s3://{BUCKET}/results")
    local_parent = tmp_path / "elsewhere"
    local_parent.mkdir()
    on_disk = new_job(store, name="onDisk", output_parent=str(local_parent))
    default = new_job(store, name="dflt")
    assert on_s3["output_dir"] == f"s3://{BUCKET}/results/{on_s3['id']}"
    for j in (on_s3, on_disk, default):
        done = runner.run_job(j["id"])
        assert done["status"] == "done"
    assert ex.out_dirs[0] == on_s3["output_dir"]                       # the CLI is given the URI
    assert (f"results/{on_s3['id']}/remote_202401_class.tif") in keys(s3, "results/")
    assert (local_parent / on_disk["id"] / "onDisk_202401_class.tif").exists()
    assert store.load(on_s3["id"])["months"][0]["outputs"] == {"quality": "remote_202401_quality.tif",
                                                               "class_map": "remote_202401_class.tif"}
    assert {j["id"] for j in store.list()} == {on_s3["id"], on_disk["id"], default["id"]}


def test_reused_month_is_uploaded_to_an_s3_results_prefix(s3):
    store = JobStore()
    ex = WritingExecutor()
    seed_store(2)
    job = new_job(store, output_parent=f"s3://{BUCKET}/results")
    done = runner_for(store, ex).run_job(job["id"])
    m = done["months"][1]
    assert m["reused"] is True and m["status"] == "done" and m["stats"]["pixels_in_polygon"] == 777
    prefix = f"results/{job['id']}/"
    assert {f"{prefix}field_202402_class.tif", f"{prefix}field_202402_quality.tif",
            f"{prefix}field_202402.stats.json"} <= set(keys(s3, prefix))
    assert len(ex.out_dirs) == 2                              # months 1 and 3 still ran their mosaic
    assert s3.get_object(Bucket=BUCKET, Key=f"{prefix}field_202402_class.tif")["Body"].read() == b"stored-class"


def test_unwritable_destination_is_rejected_up_front(s3):
    with pytest.raises(JobError, match="cannot write to the results location"):
        validate_output_parent("s3://no-such-bucket/results")
    store = JobStore()
    with pytest.raises(JobError):
        new_job(store, output_parent="s3://no-such-bucket/results")
    assert store.list() == []                                  # nothing left behind
    assert keys(s3) == []                                      # the probe object is deleted again


def test_valid_s3_prefix_probe_leaves_nothing_behind(s3):
    ref = validate_output_parent(f"s3://{BUCKET}/fresh/prefix")
    assert ref.uri == f"s3://{BUCKET}/fresh/prefix"
    assert keys(s3) == []


def test_log_is_live_locally_and_uploaded_at_job_end_and_periodically(s3, monkeypatch):
    store = JobStore()
    job = new_job(store)
    store.append_log(job["id"], "hello")
    text, off = store.read_log(job["id"])                      # live: served from the local copy, no upload yet
    assert "hello" in text and off > 0
    assert s3.get_object(Bucket=BUCKET, Key=f"pfx/jobs/{job['id']}/job.log")["Body"].read() == b""
    store.sync_log(job["id"])                                  # what the periodic uploader does
    assert b"hello" in s3.get_object(Bucket=BUCKET, Key=f"pfx/jobs/{job['id']}/job.log")["Body"].read()
    monkeypatch.setattr(J, "LOG_SYNC_SECONDS", 0.05)
    runner_for(store, WritingExecutor()).run_job(job["id"])
    body = s3.get_object(Bucket=BUCKET, Key=f"pfx/jobs/{job['id']}/job.log")["Body"].read().decode()
    assert "job done" in body                                  # the final upload carries the closing line


def test_log_of_a_job_from_another_machine_reads_the_uploaded_copy(s3, tmp_path):
    store = JobStore()
    job = new_job(store)
    store.append_log(job["id"], "from machine A")
    store.sync_log(job["id"])
    import shutil
    shutil.rmtree(tmp_path / "cache")                          # a fresh machine has no scratch log
    text, _ = JobStore().read_log(job["id"])
    assert "from machine A" in text
    other = JobStore()
    other.append_log(job["id"], "from machine B")              # resuming continues the uploaded log
    other.sync_log(job["id"])
    body = s3.get_object(Bucket=BUCKET, Key=f"pfx/jobs/{job['id']}/job.log")["Body"].read().decode()
    assert "from machine A" in body and "from machine B" in body


def test_subprocesses_inherit_the_storage_config_as_an_absolute_path(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg" / "storage.yaml"
    cfg.parent.mkdir()
    cfg.write_text(yaml.safe_dump({"backends": {"l": {"type": "local", "root": "r"}},
                                   "artifacts": {k: "l" for k in KINDS}}))
    monkeypatch.chdir(cfg.parent)
    monkeypatch.setenv(STORAGE_ENV, "storage.yaml")            # relative, as a user may have typed it
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "k")
    env = child_env()
    assert env[STORAGE_ENV] == str(cfg.resolve())
    assert env["LANDCOVER_S3_ACCESS_KEY"] == "k" and env["PYTHONUNBUFFERED"] == "1"


def test_subprocess_executor_runs_with_the_storage_env(tmp_path, monkeypatch):
    import sys
    import threading
    monkeypatch.setenv(STORAGE_ENV, str(Path(os.environ[STORAGE_ENV]).resolve()))
    log = tmp_path / "out.log"
    rc = J.subprocess_executor([sys.executable, "-c", f"import os;print(os.environ['{STORAGE_ENV}'])"],
                               log, threading.Event())
    assert rc == 0 and log.read_text().strip() == os.environ[STORAGE_ENV]


def test_mosaic_cli_publishes_monthly_outputs_to_an_s3_out_dir(s3, tmp_path):
    from landcover.cli import _publish_staged
    work = tmp_path / "work"
    work.mkdir()
    (work / "a_202401_class.tif").write_bytes(b"c")
    (work / "a_202401.stats.json").write_text("{}")
    (work / "a_202402_class.tif").write_bytes(b"d")
    (work / "aoi.geojson").write_text(json.dumps(AOI))
    dest = location(f"s3://{BUCKET}/out")
    _publish_staged(work, dest, ("a_202401",))
    assert keys(s3, "out/") == ["out/a_202401.stats.json", "out/a_202401_class.tif"]
    assert sorted(p.name for p in work.iterdir()) == ["a_202402_class.tif", "aoi.geojson"]
