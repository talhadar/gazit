"""``storage.yaml``: named backends and a kind -> (backend, sub-path) map.

Independent of the model config (and its hash). Located via ``--storage`` or the
``LANDCOVER_STORAGE`` env var (also read from ``.env``); absent both, loading fails fast.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .keys import validate_key

STORAGE_ENV = "LANDCOVER_STORAGE"

#: Artifact kinds that can be placed independently. (Raw downloads and caches are always local.)
KINDS = ("scenes", "composites", "labels", "samples", "v2_samples", "runs",
         "predictions", "jobs", "overture", "land", "classmaps")
#: Kinds a configuration may leave out: they resolve to another kind's backend, under their own path.
DEFAULTED_KINDS = {"classmaps": "composites"}


class StorageNotConfigured(RuntimeError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LocalBackendSpec(_Strict):
    type: Literal["local"]
    root: Path

    @field_validator("root")
    @classmethod
    def _resolve(cls, v: Path, info: ValidationInfo) -> Path:
        base = (info.context or {}).get("base")
        v = v.expanduser()
        return (Path(base) / v if base is not None else v).resolve()


class S3BackendSpec(_Strict):
    type: Literal["s3"]
    bucket: str
    prefix: str = ""
    endpoint_url: str | None = None
    region: str | None = None
    profile: str | None = None  # a profile *name* only; never secrets

    @field_validator("bucket")
    @classmethod
    def _bucket(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("bucket must not be empty")
        return v.strip()

    @field_validator("prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        v = v.strip("/")
        return validate_key(v, allow_empty=True)


BackendSpec = Annotated[LocalBackendSpec | S3BackendSpec, Field(discriminator="type")]


class ArtifactSpec(_Strict):
    backend: str
    path: str | None = None  # sub-path within the backend; default: the kind name

    @field_validator("path")
    @classmethod
    def _path(cls, v: str | None) -> str | None:
        return None if v is None else validate_key(v)


class StorageConfig(_Strict):
    backends: dict[str, BackendSpec]
    artifacts: dict[str, ArtifactSpec]
    cache_root: Path | None = None  # default: <config dir>/.cache/landcover
    cache_max_gb: float = 50

    @field_validator("artifacts", mode="before")
    @classmethod
    def _shorthand(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {k: {"backend": s} if isinstance(s, str) else s for k, s in v.items()}
        return v

    @field_validator("cache_root")
    @classmethod
    def _cache_root(cls, v: Path | None, info: ValidationInfo) -> Path | None:
        if v is None:
            return None
        base = (info.context or {}).get("base")
        v = v.expanduser()
        return (Path(base) / v if base is not None else v).resolve()

    @field_validator("cache_max_gb")
    @classmethod
    def _gb(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("cache_max_gb must be > 0")
        return v

    @model_validator(mode="after")
    def _check(self) -> "StorageConfig":
        unknown = sorted(set(self.artifacts) - set(KINDS))
        if unknown:
            raise ValueError(f"unknown artifact kinds {unknown}; known: {list(KINDS)}")
        for kind, like in DEFAULTED_KINDS.items():
            if kind not in self.artifacts and like in self.artifacts:
                self.artifacts[kind] = ArtifactSpec(backend=self.artifacts[like].backend, path=kind)
        missing = [k for k in KINDS if k not in self.artifacts]
        if missing:
            raise ValueError(f"artifact kinds not configured: {missing}")
        for kind, spec in self.artifacts.items():
            if spec.backend not in self.backends:
                raise ValueError(f"artifact {kind!r} references unknown backend {spec.backend!r}")
        locs = {k: self._location(k) for k in self.artifacts}
        kinds = list(locs)
        for i, a in enumerate(kinds):
            for b in kinds[i + 1:]:
                la, lb = locs[a], locs[b]
                n = min(len(la), len(lb))
                if la[:n] == lb[:n]:
                    raise ValueError(f"artifact kinds {a!r} and {b!r} resolve to the same or "
                                     f"overlapping locations")
        return self

    def kind_path(self, kind: str) -> str:
        spec = self._spec(kind)
        return spec.path or kind

    def _spec(self, kind: str) -> ArtifactSpec:
        try:
            return self.artifacts[kind]
        except KeyError:
            raise KeyError(f"unknown artifact kind {kind!r}; known: {list(KINDS)}") from None

    def _location(self, kind: str) -> tuple[str, ...]:
        """Physical location as a tuple of components, for overlap detection."""
        spec = self.artifacts[kind]
        be = self.backends[spec.backend]
        sub = tuple(self.kind_path(kind).split("/"))
        if isinstance(be, LocalBackendSpec):
            return ("local", *be.root.parts, *sub)
        base = tuple(be.prefix.split("/")) if be.prefix else ()
        return ("s3", be.endpoint_url or "", be.bucket, *base, *sub)

    @property
    def resolved_cache_root(self) -> Path:
        # set by load_storage; falls back to cwd-relative when built by hand
        return self.cache_root or Path(".cache/landcover").resolve()

    def ref(self, kind: str, key: str = ""):
        """A typed reference to ``key`` (kind-relative) of ``kind``."""
        from .ref import Ref
        return Ref.of(self, kind, key)


def load_storage(path: str | Path | None = None, env: dict[str, str] | None = None) -> StorageConfig:
    """Load and validate a storage config from ``path`` or ``$LANDCOVER_STORAGE``."""
    if path is None:
        if env is None:
            load_dotenv(find_dotenv(usecwd=True), override=False)
            env = os.environ
        path = env.get(STORAGE_ENV) or None
    if path is None:
        raise StorageNotConfigured(
            f"no storage config: pass --storage PATH or set {STORAGE_ENV} (e.g. in .env) "
            "to a storage.yaml file")
    path = Path(path).expanduser()
    if not path.is_file():
        raise StorageNotConfigured(f"storage config not found: {path}")
    base = path.resolve().parent
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = StorageConfig.model_validate(raw, context={"base": base})
    if cfg.cache_root is None:
        cfg = cfg.model_copy(update={"cache_root": base / ".cache" / "landcover"})
    return cfg
