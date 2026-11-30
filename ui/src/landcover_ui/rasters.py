"""Source identity and the UI's derived-file cache (rendered PNGs, class counts).

Derived files live in the storage config's cache area, never beside the source or in a results folder.
They are keyed by the source's identity -- backend URI plus the backend's change marker (ETag for S3,
mtime+size for local files) and size -- so a rewritten object gets a new key whatever its mtime says.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from landcover.paths import storage
from landcover.storage import Ref, as_ref


def locate(src: "Ref | Path | str") -> Ref:
    """A location ref for a local path, ``s3://`` URI or an existing Ref."""
    return as_ref(src, storage())


def identity(ref: Ref) -> str:
    """Stable key of this exact version of the source. FileNotFoundError if it is gone."""
    info = ref.stat()
    if info is None:
        raise FileNotFoundError(ref.uri)
    return hashlib.sha1(f"{ref.uri}|{info.etag}|{info.size}".encode()).hexdigest()[:32]


def derived_file(ref: Ref, suffix: str) -> Path:
    """Where the derived file ``suffix`` for this version of ``ref`` is cached."""
    ident = identity(ref)
    d = storage().resolved_cache_root / "ui" / ident[:2]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ident}{suffix}"
