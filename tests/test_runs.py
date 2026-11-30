import json

import pytest

from landcover.paths import artifact
from landcover.runs import (LegacyManifestError, allocate_run, new_manifest, publish_run, read_manifest,
                            resolve_run, run_id, staging_dir)
from landcover.storage import Ref


def test_allocation_keeps_name_and_adds_suffix_on_collision():
    a, b, c = (allocate_run("20260101T000000_abcd1234") for _ in range(3))
    assert [r.name for r in (a, b, c)] == ["20260101T000000_abcd1234", "20260101T000000_abcd1234_1",
                                           "20260101T000000_abcd1234_2"]
    assert a.kind == "runs"


def test_allocation_is_atomic_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        ids = list(ex.map(lambda _: allocate_run("v2_x").name, range(16)))
    assert len(set(ids)) == 16


def test_allocation_fails_loudly_without_conditional_writes(monkeypatch):
    class NoCond(Exception):
        response = {"Error": {"Code": "NotImplemented"}}

    def boom(self, data):
        raise NoCond()
    monkeypatch.setattr(Ref, "put_if_absent", boom)
    with pytest.raises(RuntimeError, match="conditional writes"):
        allocate_run("v2_x")


def _make_run(name="r1", **extra):
    run = allocate_run(name)
    with staging_dir() as st:
        (st / "model.txt").write_text("m")
        publish_run(run, st, new_manifest(model_file="model.txt", **extra))
    return run


def test_resolve_by_id_and_by_uri():
    run = _make_run()
    assert resolve_run("r1").uri == run.uri
    assert resolve_run(run.uri).uri == run.uri
    assert resolve_run(run) is run
    assert run_id(run) == "r1" and run_id("r1") == "r1"


def test_resolve_unknown_run_is_clear():
    with pytest.raises(FileNotFoundError, match="nope"):
        resolve_run("nope")


def test_allocated_but_unpublished_run_does_not_resolve():
    allocate_run("half")
    with pytest.raises(FileNotFoundError):
        resolve_run("half")


def test_manifest_written_last_and_readable():
    run = _make_run(parent_run="p1")
    assert (run / "model.txt").exists()
    assert read_manifest(run)["parent_run"] == "p1"


def test_old_manifest_rejected_clearly():
    run = allocate_run("old")
    (run / "manifest.json").write_text(json.dumps({"backend": "lightgbm", "parent_run": "runs/x"}))
    with pytest.raises(LegacyManifestError, match="predates the storage layer"):
        read_manifest(run)


def test_path_valued_parent_rejected():
    run = _make_run("p", parent_run="runs/x")
    with pytest.raises(LegacyManifestError, match="parent_run"):
        read_manifest(run)
