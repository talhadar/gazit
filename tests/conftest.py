"""Shared fixtures."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from landcover.storage import KINDS, STORAGE_ENV, Ref


def write_local_storage_yaml(root: Path, **extra) -> Path:
    """Write an all-local storage.yaml (every kind on one local backend) under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {"backends": {"local": {"type": "local", "root": "store"}},
           "artifacts": {k: "local" for k in KINDS}, **extra}
    path = root / "storage.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(autouse=True)
def storage_yaml(tmp_path, monkeypatch) -> Path:
    """A temp all-local storage.yaml, selected via LANDCOVER_STORAGE."""
    path = write_local_storage_yaml(tmp_path / "storage_cfg")
    monkeypatch.setenv(STORAGE_ENV, str(path))
    return path


@contextmanager
def writing(target):
    """A local path to write ``target`` (a Ref or a Path) through; published on clean exit."""
    if isinstance(target, Ref):
        with target.write() as p:
            yield p
    else:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        yield Path(target)


def local(ref) -> Path:
    """The real file behind a ref on the all-local test storage."""
    p = ref.backend.local_path(ref._full)
    assert p is not None, f"{ref} is not on local storage"
    return p


def make_run(name: str, manifest: dict | None = None, files: dict | None = None) -> Ref:
    """Allocate a run id and publish a run with the given files and (new-format) manifest."""
    from landcover.runs import allocate_run, new_manifest, publish_run, staging_dir
    run = allocate_run(name)
    with staging_dir() as st:
        for fname, data in (files or {}).items():
            (st / fname).write_bytes(data if isinstance(data, bytes) else data.encode())
        publish_run(run, st, new_manifest(**(manifest or {})))
    return run
