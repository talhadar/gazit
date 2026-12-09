"""Typed artifact reference. The single public way to address stored artifacts."""
from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

from .backends import Backend, LocalBackend, ObjectInfo, S3Backend
from .cache import get_cache
from .credentials import make_s3_client
from .config import LocalBackendSpec, S3BackendSpec, StorageConfig
from .keys import validate_key


@dataclass(frozen=True)
class RefListing:
    objects: tuple["Ref", ...]
    prefixes: tuple["Ref", ...]


@dataclass(frozen=True)
class Ref:
    """``kind`` is None for location refs. ``key`` is relative to the kind root (or, for a
    location ref, to the backend root). ``_base`` is the kind root's key inside the backend."""
    backend: Backend
    key: str
    kind: str | None = None
    _base: str = ""

    # -- construction -------------------------------------------------------------------
    @staticmethod
    def of(config: StorageConfig, kind: str, key: str = "") -> "Ref":
        validate_key(key, allow_empty=True)
        spec = config._spec(kind)
        be = config.backends[spec.backend]
        return Ref(_backend(be, config), key, kind, config.kind_path(kind))

    @staticmethod
    def parse(location: str | Path, config: StorageConfig | None = None) -> "Ref":
        """A location ref from a local path, ``file://`` or ``s3://bucket/key`` URI.

        An ``s3://`` location uses the credentials of the configured S3 backend for that
        bucket (when ``config`` is given), else the default artifact credentials.
        """
        s = str(location)
        if s.startswith("s3://"):
            bucket, _, key = s[len("s3://"):].partition("/")
            if not bucket:
                raise ValueError(f"invalid s3 location {s!r}: no bucket")
            validate_key(key, allow_empty=True)
            spec = next((b for b in (config.backends.values() if config else ())
                         if isinstance(b, S3BackendSpec) and b.bucket == bucket), None)
            if spec is not None:
                be = S3Backend(_client(spec), bucket, cache=_cache(config))
            else:
                be = S3Backend(make_s3_client(), bucket, cache=_cache(config))
            return Ref(be, key)
        if "://" in s:
            if s.startswith("file://"):
                s = s[len("file://"):]
            else:
                raise NotImplementedError(f"unsupported location scheme in {s!r}")
        p = Path(s).expanduser().resolve()
        root = Path(p.anchor)
        key = "/".join(p.relative_to(root).parts)
        return Ref(LocalBackend(root), key)

    # -- naming -------------------------------------------------------------------------
    @property
    def _full(self) -> str:
        return "/".join(x for x in (self._base, self.key) if x)

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]

    @property
    def suffix(self) -> str:
        n = self.name
        i = n.rfind(".")
        return n[i:] if i > 0 else ""

    @property
    def uri(self) -> str:
        return self.backend.uri(self._full)

    def __str__(self) -> str:
        return self.uri

    def __truediv__(self, sub: str) -> "Ref":
        validate_key(sub)
        return replace(self, key=f"{self.key}/{sub}" if self.key else sub)

    @property
    def parent(self) -> "Ref":
        if not self.key:
            raise ValueError(f"{self} is a root and has no parent")
        return replace(self, key=self.key.rpartition("/")[0])

    def sibling(self, name: str) -> "Ref":
        return self.parent / name

    def with_suffix(self, suffix: str) -> "Ref":
        if suffix and not suffix.startswith("."):
            raise ValueError(f"invalid suffix {suffix!r}")
        stem = self.name[: len(self.name) - len(self.suffix)]
        return self.sibling(stem + suffix)

    # -- operations ---------------------------------------------------------------------
    def local_path(self) -> Path | None:
        """The real filesystem path for refs on a local backend, else None. Only for local-only
        operations (revealing a folder, listing a directory); read/write through ``read``/``write``."""
        return self.backend.local_path(self._full)

    def stat(self) -> ObjectInfo | None:
        return self.backend.head(self._full)

    def exists(self) -> bool:
        return self.stat() is not None

    @contextmanager
    def read(self) -> Iterator[Path]:
        """Yield a local path for reading (the real file for local backends)."""
        cache = getattr(self.backend, "cache", None)
        if cache is not None:
            with cache.open(self.backend, self._full) as p:
                yield p
            return
        path = self.backend.local_path(self._full)
        if path is not None:
            if self.stat() is None:
                raise FileNotFoundError(str(self))
            yield path
            return
        tmp = Path(tempfile.mkdtemp(prefix=".dl-"))
        try:
            dest = tmp / (self.name or "object")
            self.backend.download(self._full, dest)  # FileNotFoundError if missing
            yield dest
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @contextmanager
    def write(self) -> Iterator[Path]:
        """Yield a temp local path; the object is published only if the block exits cleanly."""
        staged = self.backend.begin_write(self._full)
        try:
            yield staged
            if not staged.exists():
                raise FileNotFoundError(f"nothing was written to the staged path for {self}")
            self.backend.commit_write(staged, self._full)
        except BaseException:
            self.backend.abort_write(staged)
            raise

    def read_text(self) -> str:
        with self.read() as p:
            return p.read_text(encoding="utf-8")

    def write_text(self, text: str) -> None:
        with self.write() as p:
            p.write_text(text, encoding="utf-8")

    def read_json(self) -> Any:
        return json.loads(self.read_text())

    def write_json(self, obj: Any, **kw: Any) -> None:
        self.write_text(json.dumps(obj, **kw))

    def put_if_absent(self, data: bytes) -> bool:
        """Create the object only if absent. True if created, False if it already existed."""
        return self.backend.put_if_absent(self._full, data)

    def list(self, delimiter: bool = False) -> RefListing:
        """Objects under this ref as a prefix; with ``delimiter`` only direct children, plus
        the child "folders" as ``prefixes``."""
        res = self.backend.list(self._full, delimiter)
        cut = len(self._base) + 1 if self._base else 0
        mk = lambda k: replace(self, key=k[cut:])  # noqa: E731
        return RefListing(tuple(mk(k) for k in res.keys), tuple(mk(k) for k in res.prefixes))

    def delete(self) -> bool:
        """Delete this object. False if it did not exist."""
        return self.backend.delete(self._full)

    def evict(self) -> int:
        """Drop this object's local cache copy (the stored object is untouched). Returns bytes freed; 0 if
        there was none, it is in use, or the backend has no cache."""
        cache = getattr(self.backend, "cache", None)
        return cache.drop(self.backend, self._full) if cache is not None else 0


def _client(spec: S3BackendSpec) -> Any:
    return make_s3_client(profile=spec.profile, endpoint_url=spec.endpoint_url, region=spec.region)


def _cache(config: StorageConfig | None) -> Any:
    return get_cache(config.resolved_cache_root, config.cache_max_gb) if config else None


def _backend(spec: LocalBackendSpec | S3BackendSpec, config: StorageConfig) -> Backend:
    if isinstance(spec, LocalBackendSpec):
        return LocalBackend(spec.root)
    return S3Backend(_client(spec), spec.bucket, spec.prefix, cache=_cache(config))


def as_ref(x: "Ref | str | Path", config: StorageConfig | None = None) -> Ref:
    """``x`` itself if already a Ref, else a location ref parsed from a local path / URI."""
    return x if isinstance(x, Ref) else Ref.parse(x, config)


@contextmanager
def read_all(refs: "list[Ref | str | Path]") -> Iterator[list[Path]]:
    """Open several refs for reading at once; yields their local paths in order."""
    with ExitStack() as stack:
        yield [stack.enter_context(as_ref(r).read()) for r in refs]
