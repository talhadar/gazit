"""CDSE S3 band download: resumable, size-checked. The only module that talks to CDSE storage."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from .credentials import S3Credentials, load_credentials
from .paths import raw_path

log = logging.getLogger("landcover_v3.s3fetch")
CHUNK = 1 << 20


class Fetched(NamedTuple):
    path: Path
    nbytes: int  # bytes actually transferred by this call (0 when served from cache)


class Fetcher(Protocol):
    def fetch(self, product_id: str, band: str, href: str) -> Fetched: ...


def split_s3_href(href: str) -> tuple[str, str]:
    if not href.startswith("s3://"):
        raise ValueError(f"not an s3 href: {href!r}")
    bucket, _, key = href[5:].partition("/")
    return bucket, key


class S3Fetcher:
    def __init__(self, creds: S3Credentials | None = None, client: Any = None):
        if client is None:
            import boto3
            creds = creds or load_credentials()
            client = boto3.client("s3", endpoint_url=creds.endpoint_url,
                                  aws_access_key_id=creds.access_key,
                                  aws_secret_access_key=creds.secret_key)
        self.client = client

    def fetch(self, product_id: str, band: str, href: str) -> Fetched:
        """Download one band file into the raw cache; no-op if complete, resumes if partial.
        Reports the bytes actually transferred (0 if cached, the remainder if resumed)."""
        dest = raw_path(product_id, band)
        bucket, key = split_s3_href(href)
        size = self.client.head_object(Bucket=bucket, Key=key)["ContentLength"]
        if dest.exists() and dest.stat().st_size == size:
            return Fetched(dest, 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        have = part.stat().st_size if part.exists() else 0
        if have > size:  # corrupt partial
            part.unlink()
            have = 0
        start = have
        if have < size:
            kw = {"Range": f"bytes={have}-"} if have else {}
            body = self.client.get_object(Bucket=bucket, Key=key, **kw)["Body"]
            log.info("download %s/%s %s(%d bytes)", product_id, band, "resume " if have else "", size - have)
            with open(part, "ab") as f:
                for chunk in iter(lambda: body.read(CHUNK), b""):
                    f.write(chunk)
        if part.stat().st_size != size:
            raise IOError(f"{key}: size mismatch {part.stat().st_size} != {size}; rerun to resume")
        part.replace(dest)
        return Fetched(dest, size - start)
