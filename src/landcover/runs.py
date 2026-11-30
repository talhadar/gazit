"""Run registry: atomic run-id allocation, id/URI resolution and portable manifests.

A run is a folder in the ``runs`` kind (``runs/<run_id>/``) holding the model, metrics and a
``manifest.json`` that is written last, so its presence means the run is complete. Run ids are claimed
with a put-if-absent marker object, so two concurrent trainings never share a run. Manifests and job
records refer to runs by id (never by filesystem path); predictions live under
``predictions/<run_id>/...``.
"""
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
MANIFEST_VERSION = 2          # manifests without it (or with filesystem paths) predate the storage layer
CLAIM = ".claim"
MAX_SUFFIX = 99

# S3 error codes of a store that ignores or rejects ``If-None-Match``.
_NO_CONDITIONAL = {"NotImplemented", "XNotImplemented", "InvalidArgument", "InvalidRequest", "MethodNotAllowed"}


class RunError(ValueError):
    pass


class LegacyManifestError(RunError):
    pass


def utc_stamp() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"


def _claim(marker: Ref) -> bool:
    body = json.dumps({"claimed": datetime.now(timezone.utc).isoformat()}).encode()
    try:
        return marker.put_if_absent(body)
    except Exception as e:  # botocore ClientError without importing botocore here
        code = getattr(e, "response", {}).get("Error", {}).get("Code") if hasattr(e, "response") else None
        if code in _NO_CONDITIONAL:
            raise RuntimeError(f"cannot allocate run ids: the storage backend for {marker} does not support "
                               f"conditional writes (If-None-Match); refusing to risk run-id collisions") from e
        raise


def allocate_run(base: str) -> Ref:
    """Claim a fresh run id ``base`` (or ``base_1`` ... ``base_99`` on collision); returns its folder ref."""
    root = artifact("runs")
    for i in range(MAX_SUFFIX + 1):
        run = root / (base if i == 0 else f"{base}_{i}")
        if _claim(run / CLAIM):
            return run
    raise RuntimeError(f"could not allocate a run id for {base!r}")


def run_id(run: Ref | str | Path) -> str:
    return run.name if isinstance(run, Ref) else Path(str(run)).name


def resolve_run(run: Ref | str | Path) -> Ref:
    """A run ref from a run id (under the ``runs`` kind), a full URI / path, or an existing ref.
    Fails clearly when the run does not exist (no manifest)."""
    if isinstance(run, Ref):
        ref = run
    else:
        s = str(run)
        if "://" in s or "/" in s or "\\" in s:
            ref = Ref.parse(s, storage())
        else:
            ref = artifact("runs", s)
    if not (ref / MANIFEST).exists():
        raise FileNotFoundError(f"run {str(run)!r} not found: no {MANIFEST} at {ref}")
    return ref


def list_run_ids() -> list[str]:
    return sorted(p.name for p in artifact("runs").list(delimiter=True).prefixes)


def _has_path(v) -> bool:
    return isinstance(v, str) and ("/" in v or "\\" in v)


def read_manifest(run: Ref) -> dict:
    """The run's manifest; manifests of the old path-based format are rejected."""
    m = (run / MANIFEST).read_json()
    if m.get("manifest_version") != MANIFEST_VERSION:
        raise LegacyManifestError(
            f"{run}: the manifest predates the storage layer (path-based, no manifest_version). "
            f"Retrain the run, or rewrite its manifest to the new format (see docs/running-the-pipeline.md).")
    for key in ("parent_run", "baseline"):
        if _has_path(m.get(key)):
            raise LegacyManifestError(f"{run}: {key} {m[key]!r} is a path; manifests store run ids")
    return m


def new_manifest(**fields) -> dict:
    return {"manifest_version": MANIFEST_VERSION, **fields}


@contextmanager
def staging_dir() -> Iterator[Path]:
    """A local scratch folder (in the cache area) to assemble a run in before publishing it."""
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
        if f.is_file() and f.name != MANIFEST:
            with (run / f.name).write() as dest:
                shutil.copyfile(f, dest)
    (run / MANIFEST).write_json(manifest, indent=2)


@contextmanager
def model_dir(run: Ref, model_file: str) -> Iterator[Path]:
    """A local folder in which ``model_file`` of ``run`` can be opened by name."""
    with (run / model_file).read() as p:
        if p.name == model_file:
            yield p.parent
            return
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / model_file).symlink_to(p)
            yield Path(d)
