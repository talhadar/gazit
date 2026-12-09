"""Source identity and the UI's derived-file cache (rendered PNGs), kept in the storage config's cache area."""
from __future__ import annotations

import hashlib
from pathlib import Path

from landcover_v3.paths import storage
from landcover_v3.storage import Ref


def identity(ref: Ref) -> str:
    info = ref.stat()
    if info is None:
        raise FileNotFoundError(ref.uri)
    return hashlib.sha1(f"{ref.uri}|{info.etag}|{info.size}".encode()).hexdigest()[:32]


def derived_file(ref: Ref, suffix: str) -> Path:
    ident = identity(ref)
    d = storage().resolved_cache_root / "ui" / ident[:2]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ident}{suffix}"
