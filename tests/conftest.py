"""Shared fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from landcover.storage import KINDS, STORAGE_ENV


def write_local_storage_yaml(root: Path, **extra) -> Path:
    """Write an all-local storage.yaml (every kind on one local backend) under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {"backends": {"local": {"type": "local", "root": "store"}},
           "artifacts": {k: "local" for k in KINDS}, **extra}
    path = root / "storage.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def storage_yaml(tmp_path, monkeypatch) -> Path:
    """A temp all-local storage.yaml, selected via LANDCOVER_STORAGE."""
    path = write_local_storage_yaml(tmp_path / "storage_cfg")
    monkeypatch.setenv(STORAGE_ENV, str(path))
    return path
