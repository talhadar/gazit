"""The S3 place of the folder browser: list prefixes in the configured bucket, name a new (implicit) prefix.

S3 has no folders: a prefix exists once something is stored under it, so "new folder" only validates the name
and returns the prefix to use. Like the local browser, the routes that call this are for loopback clients only.
"""
from __future__ import annotations

from typing import Any

from landcover.storage import StorageConfig
from landcover.storage.config import S3BackendSpec
from landcover.storage.ref import Ref

from .fsbrowse import FsError

_BAD_CHARS = set('\\\0')


def configured_bucket(config: StorageConfig) -> str | None:
    """The bucket results can be placed in: the one behind the ``jobs`` kind when it is S3, else the first S3 backend."""
    jobs = config.backends.get(config.artifacts["jobs"].backend)
    if isinstance(jobs, S3BackendSpec):
        return jobs.bucket
    return next((b.bucket for b in config.backends.values() if isinstance(b, S3BackendSpec)), None)


def _clean_prefix(prefix: object) -> str:
    if prefix is None:
        return ""
    if not isinstance(prefix, str):
        raise FsError(422, "the prefix must be text")
    p = prefix.strip().rstrip("/")
    if p and (any(c in _BAD_CHARS for c in p) or any(s in ("", ".", "..") for s in p.split("/"))):
        raise FsError(422, "that is not a usable S3 prefix")
    return p


def _uri(bucket: str, prefix: str) -> str:
    return f"s3://{bucket}/{prefix}" if prefix else f"s3://{bucket}"


def _ref(config: StorageConfig, bucket: str, prefix: str) -> Ref:
    return Ref.parse(_uri(bucket, prefix), config)


def _children(config: StorageConfig, bucket: str, prefix: str) -> list[str]:
    ref = _ref(config, bucket, prefix)
    listing = ref.list(delimiter=True)
    return sorted((r.name for r in listing.prefixes), key=lambda n: (n.lower(), n))


def list_prefixes(config: StorageConfig, prefix: object) -> dict[str, Any]:
    """Child prefixes of ``prefix`` (names only). A listing failure comes back as ``error``, not a 5xx."""
    bucket = configured_bucket(config)
    if bucket is None:
        raise FsError(404, "no S3 bucket is configured")
    p = _clean_prefix(prefix)
    parent = None if not p else p.rpartition("/")[0]
    res: dict[str, Any] = {"bucket": bucket, "prefix": p, "uri": _uri(bucket, p), "parent": parent,
                           "dirs": [], "error": None}
    try:
        res["dirs"] = _children(config, bucket, p)
    except Exception as e:      # credentials, network, access denied: shown in the dialog
        res["error"] = f"cannot list {res['uri']}: {getattr(e, 'response', {}).get('Error', {}).get('Code') or e}"
    return res


def new_prefix(config: StorageConfig, prefix: object, name: object) -> dict[str, str]:
    """``prefix/name`` as an implicit prefix. Nothing is written; it exists once results are stored under it."""
    bucket = configured_bucket(config)
    if bucket is None:
        raise FsError(404, "no S3 bucket is configured")
    if not isinstance(name, str) or not name.strip():
        raise FsError(422, "enter a folder name")
    n = name.strip()
    if "/" in n or any(c in _BAD_CHARS for c in n) or any(ord(c) < 32 for c in n) or n in (".", ".."):
        raise FsError(422, "a folder name cannot contain / or \\")
    if len(n.encode()) > 255:
        raise FsError(422, "that name is too long")
    base = _clean_prefix(prefix)
    full = f"{base}/{n}" if base else n
    try:
        taken = n in _children(config, bucket, base)
    except Exception as e:
        raise FsError(422, f"cannot check {_uri(bucket, base)}: {e}")
    if taken:
        raise FsError(422, f"'{n}' already exists here")
    return {"prefix": full, "uri": _uri(bucket, full)}
