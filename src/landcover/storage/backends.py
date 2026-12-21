"""Storage backends. One narrow interface; this module holds the local implementation."""
from __future__ import annotations

import logging
import os
import shutil
import stat
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from botocore.exceptions import ClientError

TMP_PREFIX = ".tmp-"
LOG_DOWNLOADS_FROM_BYTES = 64 * 2**20   # S3 reads at least this big log start, progress and end
PROGRESS_STEP_PCT = 10
log = logging.getLogger("landcover.storage")


def _size(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _elapsed(s: float) -> str:
    m, s = divmod(int(round(s)), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


class _Progress:
    """boto3 transfer callback: logs every ``PROGRESS_STEP_PCT`` percent. The transfer manager calls it
    from several threads at once."""

    def __init__(self, uri: str, size: int):
        self.name, self.size, self.done = uri.rsplit("/", 1)[-1], size, 0
        self.next_pct, self.t0, self._mu = PROGRESS_STEP_PCT, time.monotonic(), threading.Lock()
        log.info("fetch %s (%s)", uri, _size(size))

    def _rate(self) -> str:
        return f"{self.done / max(time.monotonic() - self.t0, 1e-6) / 1e6:.1f} MB/s"

    def __call__(self, n: int) -> None:
        with self._mu:
            self.done += n
            pct = 100 * self.done / self.size
            if pct >= self.next_pct and pct < 100:
                log.info("  %s %d%% · %s", self.name, pct, self._rate())
                while self.next_pct <= pct:
                    self.next_pct += PROGRESS_STEP_PCT

    def finished(self) -> None:
        log.info("fetched %s in %s · %s", self.name, _elapsed(time.monotonic() - self.t0), self._rate())


@dataclass(frozen=True)
class ObjectInfo:
    size: int
    etag: str  # opaque change marker (local: mtime_ns-size)


@dataclass(frozen=True)
class Listing:
    keys: tuple[str, ...]      # objects directly/recursively under the prefix (backend keys)
    prefixes: tuple[str, ...]  # "folders" (only when a delimiter was requested), no trailing '/'


class Backend(Protocol):
    def head(self, key: str) -> ObjectInfo | None: ...
    def local_path(self, key: str) -> Path | None: ...
    def download(self, key: str, dest: Path, size: int | None = None) -> None: ...
    def begin_write(self, key: str) -> Path: ...
    def commit_write(self, staged: Path, key: str) -> None: ...
    def abort_write(self, staged: Path) -> None: ...
    def put_if_absent(self, key: str, data: bytes) -> bool: ...
    def list(self, prefix: str, delimiter: bool = False) -> Listing: ...
    def delete(self, key: str) -> bool: ...
    def uri(self, key: str) -> str: ...


@dataclass(frozen=True)
class LocalBackend:
    """Files under ``root``, read and written in place (no cache copy)."""
    root: Path

    def _p(self, key: str) -> Path:
        return self.root.joinpath(*key.split("/")) if key else self.root

    def head(self, key: str) -> ObjectInfo | None:
        try:
            st = self._p(key).stat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        if not stat.S_ISREG(st.st_mode):
            return None  # folders are not objects
        return ObjectInfo(st.st_size, f"{st.st_mtime_ns}-{st.st_size}")

    def local_path(self, key: str) -> Path | None:
        return self._p(key)

    def download(self, key: str, dest: Path, size: int | None = None) -> None:
        try:
            shutil.copyfile(self._p(key), dest)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise FileNotFoundError(key) from None

    def begin_write(self, key: str) -> Path:
        dest = self._p(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # keep the real suffix last: GDAL/pyarrow pick drivers by extension
        return dest.with_name(f"{TMP_PREFIX}{uuid.uuid4().hex[:12]}-{dest.name}")

    def commit_write(self, staged: Path, key: str) -> None:
        os.replace(staged, self._p(key))

    def abort_write(self, staged: Path) -> None:
        staged.unlink(missing_ok=True)

    def put_if_absent(self, key: str, data: bytes) -> bool:
        staged = self.begin_write(key)
        try:
            staged.write_bytes(data)
            dest = self._p(key)
            if dest.exists():
                return False
            try:
                os.link(staged, dest)  # atomic, fails if the target exists
            except FileExistsError:
                return False
            except OSError:  # no hard-link support: exclusive create instead
                try:
                    fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    return False
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
            return True
        finally:
            staged.unlink(missing_ok=True)

    def list(self, prefix: str, delimiter: bool = False) -> Listing:
        base = self._p(prefix)
        if not base.is_dir():
            return Listing((), ())
        pre = f"{prefix}/" if prefix else ""
        keys: list[str] = []
        dirs: list[str] = []
        if delimiter:
            for e in sorted(base.iterdir(), key=lambda p: p.name):
                if e.name.startswith(TMP_PREFIX):
                    continue
                (dirs if e.is_dir() else keys).append(pre + e.name)
        else:
            for dirpath, dirnames, files in os.walk(base):
                dirnames.sort()
                rel = Path(dirpath).relative_to(base).as_posix()
                for f in sorted(files):
                    if not f.startswith(TMP_PREFIX):
                        keys.append(pre + (f if rel == "." else f"{rel}/{f}"))
        return Listing(tuple(keys), tuple(dirs))

    def delete(self, key: str) -> bool:
        p = self._p(key)
        if p.is_dir():
            return False  # folders are not objects
        try:
            p.unlink()
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def uri(self, key: str) -> str:
        return self._p(key).as_uri()


@dataclass(frozen=True)
class S3Backend:
    """Objects under ``prefix`` in ``bucket``. Works with AWS and S3-compatible stores.

    Reads are downloaded to a temp file by ``Ref.read``; writes are staged in a temp dir and
    uploaded (multipart via the boto3 transfer manager) on commit.
    """
    client: Any
    bucket: str
    prefix: str = ""
    cache: Any = field(default=None, compare=False, repr=False)  # storage.cache.Cache

    def _k(self, key: str) -> str:
        return "/".join(x for x in (self.prefix, key) if x)

    def _rel(self, full: str) -> str:
        return full[len(self.prefix) + 1:] if self.prefix else full

    def head(self, key: str) -> ObjectInfo | None:
        try:
            r = self.client.head_object(Bucket=self.bucket, Key=self._k(key))
        except ClientError as e:
            if _code(e) in _MISSING:
                return None
            raise
        return ObjectInfo(r["ContentLength"], r["ETag"].strip('"'))

    def local_path(self, key: str) -> Path | None:
        return None

    def download(self, key: str, dest: Path, size: int | None = None) -> None:
        """``size`` (the object's size, when the caller already knows it) turns on progress logging for
        objects of at least ``LOG_DOWNLOADS_FROM_BYTES``."""
        progress = _Progress(self.uri(key), size) if size is not None and size >= LOG_DOWNLOADS_FROM_BYTES else None
        try:
            self.client.download_file(self.bucket, self._k(key), str(dest), Callback=progress)
        except ClientError as e:
            if _code(e) in _MISSING:
                raise FileNotFoundError(key) from None
            raise
        if progress is not None:
            progress.finished()

    def begin_write(self, key: str) -> Path:
        d = Path(tempfile.mkdtemp(prefix=TMP_PREFIX))
        return d / key.rsplit("/", 1)[-1]

    def commit_write(self, staged: Path, key: str) -> None:
        try:
            self.client.upload_file(str(staged), self.bucket, self._k(key))
            if self.cache is not None:
                self.cache.forget(self, key)
                try:
                    self.cache.populate(self, key, staged)  # write-through, best effort
                except (OSError, ClientError):
                    pass
        finally:
            self.abort_write(staged)

    def abort_write(self, staged: Path) -> None:
        shutil.rmtree(staged.parent, ignore_errors=True)

    def put_if_absent(self, key: str, data: bytes) -> bool:
        try:
            self.client.put_object(Bucket=self.bucket, Key=self._k(key), Body=data,
                                   IfNoneMatch="*")
        except ClientError as e:
            if _code(e) == "PreconditionFailed":
                return False
            raise
        return True

    def list(self, prefix: str, delimiter: bool = False) -> Listing:
        full = self._k(prefix)
        kw: dict[str, Any] = {"Bucket": self.bucket, "Prefix": f"{full}/" if full else ""}
        if delimiter:
            kw["Delimiter"] = "/"
        keys: list[str] = []
        dirs: list[str] = []
        for page in self.client.get_paginator("list_objects_v2").paginate(**kw):
            keys += [self._rel(o["Key"]) for o in page.get("Contents", [])
                     if not o["Key"].endswith("/")]
            dirs += [self._rel(p["Prefix"].rstrip("/")) for p in page.get("CommonPrefixes", [])]
        return Listing(tuple(keys), tuple(dirs))

    def delete(self, key: str) -> bool:
        if self.head(key) is None:
            return False
        self.client.delete_object(Bucket=self.bucket, Key=self._k(key))
        if self.cache is not None:
            self.cache.forget(self, key)
        return True

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._k(key)}"


_MISSING = {"404", "NoSuchKey", "NotFound"}


def _code(e: ClientError) -> str:
    return str(e.response.get("Error", {}).get("Code", ""))
