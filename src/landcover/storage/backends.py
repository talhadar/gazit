"""Storage backends. One narrow interface; this module holds the local implementation."""
from __future__ import annotations

import os
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

TMP_PREFIX = ".tmp-"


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
