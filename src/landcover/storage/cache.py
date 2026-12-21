"""Local cache for S3 objects.

Layout: ``<root>/s3/<id>/{<name>, meta.json, lock, pin}`` where ``<id>`` hashes the object URI.
``meta.json`` (size + ETag) is the sidecar the cached file is validated against; its mtime is the
LRU clock. Downloads go to ``<name>.part`` and are atomically renamed under the per-object
``lock`` (flock, so it works across processes). Readers hold a shared flock on ``pin`` while a read
context is open; eviction only removes entries it can lock exclusively, so in-use files survive.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MAX_GB = 50


@contextmanager
def _flock(path: Path, mode: int, block: bool = True) -> Iterator[bool]:
    """Hold an flock on ``path``. Non-blocking mode yields False (and holds nothing) if busy."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    got = False
    try:
        try:
            fcntl.flock(fd, mode | (0 if block else fcntl.LOCK_NB))
            got = True
        except BlockingIOError:
            pass
        yield got
    finally:
        if got:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@dataclass(frozen=True)
class _Entry:
    dir: Path
    name: str

    @property
    def data(self) -> Path:
        return self.dir / self.name

    @property
    def part(self) -> Path:
        return self.dir / f"{self.name}.part"

    @property
    def meta(self) -> Path:
        return self.dir / "meta.json"

    @property
    def lock(self) -> Path:
        return self.dir / "lock"

    @property
    def pin(self) -> Path:
        return self.dir / "pin"


class Cache:
    def __init__(self, root: Path | str, max_gb: float = DEFAULT_MAX_GB):
        self.root = Path(root) / "s3"
        self.max_bytes = int(max_gb * 1024 ** 3)
        self._mu = threading.Lock()
        self._depth = 0
        self._memo: dict[str, Any] = {}

    # -- stages -------------------------------------------------------------------------
    @contextmanager
    def stage(self) -> Iterator[None]:
        """Within a stage, an object is validated against S3 (HEAD) at most once."""
        with self._mu:
            self._depth += 1
        try:
            yield
        finally:
            with self._mu:
                self._depth -= 1
                if self._depth == 0:
                    self._memo.clear()

    def forget(self, backend: Any, key: str) -> None:
        with self._mu:
            self._memo.pop(backend.uri(key), None)

    def _head(self, backend: Any, key: str, uri: str) -> Any:
        with self._mu:
            if uri in self._memo:
                return self._memo[uri]
        info = backend.head(key)
        if info is None:
            raise FileNotFoundError(uri)
        with self._mu:
            if self._depth:
                self._memo[uri] = info
        return info

    # -- entries ------------------------------------------------------------------------
    def _entry_dir(self, uri: str) -> Path:
        return self.root / hashlib.sha1(uri.encode()).hexdigest()[:24]

    def _entry(self, uri: str, key: str) -> _Entry:
        d = self._entry_dir(uri)
        d.mkdir(parents=True, exist_ok=True)
        return _Entry(d, key.rsplit("/", 1)[-1] or "object")

    @staticmethod
    def _fresh(e: _Entry, info: Any) -> bool:
        try:
            meta = json.loads(e.meta.read_text())
            return (meta["etag"] == info.etag and meta["size"] == info.size
                    and e.data.stat().st_size == info.size)
        except (OSError, ValueError, KeyError):
            return False

    @staticmethod
    def _write_meta(e: _Entry, info: Any) -> None:
        tmp = e.dir / "meta.json.tmp"
        tmp.write_text(json.dumps({"etag": info.etag, "size": info.size}))
        os.replace(tmp, e.meta)

    # -- public -------------------------------------------------------------------------
    def has_fresh(self, backend: Any, key: str) -> bool:
        """An up-to-date copy is already cached, so ``ensure`` would not download anything."""
        uri = backend.uri(key)
        d = self._entry_dir(uri)
        if not d.is_dir():
            return False
        try:
            info = self._head(backend, key, uri)
        except FileNotFoundError:
            return False
        return self._fresh(_Entry(d, key.rsplit("/", 1)[-1] or "object"), info)

    def ensure(self, backend: Any, key: str) -> Path:
        """Local path of an up-to-date copy of the object (downloaded if missing or changed)."""
        uri = backend.uri(key)
        info = self._head(backend, key, uri)
        e = self._entry(uri, key)
        if self._fresh(e, info):
            self._touch(e)
            return e.data
        with _flock(e.lock, fcntl.LOCK_EX):
            if not self._fresh(e, info):  # another process may have fetched it meanwhile
                e.part.unlink(missing_ok=True)
                e.meta.unlink(missing_ok=True)
                try:
                    backend.download(key, e.part, size=info.size)
                    os.replace(e.part, e.data)
                finally:
                    e.part.unlink(missing_ok=True)
                self._write_meta(e, info)
        self._touch(e)
        self.evict(keep=e.dir)
        return e.data

    @contextmanager
    def open(self, backend: Any, key: str) -> Iterator[Path]:
        """``ensure`` the object and pin it (immune to eviction) until the block exits."""
        e = self._entry(backend.uri(key), key)
        with _flock(e.pin, fcntl.LOCK_SH):
            yield self.ensure(backend, key)

    def populate(self, backend: Any, key: str, src: Path) -> None:
        """Write-through: seed the cache with a just-uploaded file."""
        uri = backend.uri(key)
        info = backend.head(key)
        if info is None or info.size != src.stat().st_size:
            return  # object gone or overwritten by someone else: don't cache our bytes under it
        e = self._entry(uri, key)
        with _flock(e.lock, fcntl.LOCK_EX):
            e.meta.unlink(missing_ok=True)  # never leave old meta next to new data
            try:
                shutil.copyfile(src, e.part)
                os.replace(e.part, e.data)
            finally:
                e.part.unlink(missing_ok=True)
            self._write_meta(e, info)
        with self._mu:
            if self._depth:
                self._memo[uri] = info
        self.evict(keep=e.dir)

    # -- eviction -----------------------------------------------------------------------
    def drop(self, backend: Any, key: str) -> int:
        """Evict this one object's cache copy (never the S3 object). Returns bytes freed; 0 if it was not
        cached or is in use."""
        uri = backend.uri(key)
        self.forget(backend, key)
        d = self.root / hashlib.sha1(uri.encode()).hexdigest()[:24]
        if not d.is_dir():
            return 0
        with _flock(d / "pin", fcntl.LOCK_EX, block=False) as free:
            if not free:
                return 0
            with _flock(d / "lock", fcntl.LOCK_EX, block=False) as free2:
                if not free2:
                    return 0
                freed = 0
                for f in d.iterdir():
                    if f.name not in ("lock", "pin"):
                        if f.name == key.rsplit("/", 1)[-1]:
                            freed = f.stat().st_size
                        f.unlink(missing_ok=True)
                return freed

    @staticmethod
    def _touch(e: _Entry) -> None:
        try:
            os.utime(e.meta)
        except OSError:
            pass

    def evict(self, keep: Path | None = None) -> None:
        """Remove least-recently-used entries until under the size limit; skips pinned ones."""
        if not self.root.is_dir():
            return
        entries = []
        for d in self.root.iterdir():
            try:
                size = json.loads((d / "meta.json").read_text())["size"]
                entries.append(((d / "meta.json").stat().st_mtime, size, d))
            except (OSError, ValueError, KeyError):
                continue
        total = sum(s for _, s, _ in entries)
        for _, size, d in sorted(entries):
            if total <= self.max_bytes:
                break
            if keep is not None and d == keep:
                continue
            with _flock(d / "pin", fcntl.LOCK_EX, block=False) as free:
                if not free:
                    continue  # in use
                with _flock(d / "lock", fcntl.LOCK_EX, block=False) as free2:
                    if not free2:
                        continue
                    for f in d.iterdir():
                        if f.name not in ("lock", "pin"):
                            f.unlink(missing_ok=True)
                    total -= size


_caches: dict[tuple[Path, float], Cache] = {}
_caches_mu = threading.Lock()


def get_cache(root: Path | str, max_gb: float = DEFAULT_MAX_GB) -> Cache:
    """Process-wide cache instance per (root, limit), so stages are shared."""
    k = (Path(root).resolve(), float(max_gb))
    with _caches_mu:
        if k not in _caches:
            _caches[k] = Cache(k[0], max_gb)
        return _caches[k]
