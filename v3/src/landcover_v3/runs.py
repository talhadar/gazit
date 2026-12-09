"""Run registry: an atomically claimed folder in the ``runs`` kind holding the model and a ``manifest.json`` written
last (its presence means the run is complete)."""
from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .paths import artifact, storage
from .storage import Ref

MANIFEST = "manifest.json"
CLAIM = ".claim"
MAX_SUFFIX = 99


def utc_stamp() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"


def allocate_run(base: str) -> Ref:
    """Claim a fresh run id ``base`` (or ``base_1`` ... on collision); returns its folder."""
    root = artifact("runs")
    body = json.dumps({"claimed": datetime.now(timezone.utc).isoformat()}).encode()
    for i in range(MAX_SUFFIX + 1):
        run = root / (base if i == 0 else f"{base}_{i}")
        if (run / CLAIM).put_if_absent(body):
            return run
    raise RuntimeError(f"could not allocate a run id for {base!r}")


def resolve_run(run: Ref | str) -> Ref:
    """A run folder from its id; fails clearly if the run is missing or unfinished."""
    ref = run if isinstance(run, Ref) else artifact("runs", str(run))
    if not (ref / MANIFEST).exists():
        raise FileNotFoundError(f"run {str(run)!r} not found: no {MANIFEST} at {ref}")
    return ref


def read_manifest(run: Ref) -> dict:
    return (run / MANIFEST).read_json()


@contextmanager
def staging_dir() -> Iterator[Path]:
    root = storage().resolved_cache_root / "staging"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def publish_run(run: Ref, staging: Path, manifest: dict) -> None:
    """Upload the staged files, then the manifest last."""
    for f in sorted(staging.iterdir()):
        if f.is_file():
            with (run / f.name).write() as dest:
                shutil.copyfile(f, dest)
    (run / MANIFEST).write_json(manifest, indent=2)
