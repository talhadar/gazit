"""Artifact key validation: relative, '/'-separated, no '..'."""
from __future__ import annotations


class InvalidKey(ValueError):
    pass


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """Return ``key`` unchanged if it is a safe relative '/'-separated key, else raise."""
    if not isinstance(key, str):
        raise InvalidKey(f"key must be a string, got {type(key).__name__}")
    if key == "":
        if allow_empty:
            return key
        raise InvalidKey("key must not be empty")
    if "\x00" in key or "\\" in key:
        raise InvalidKey(f"invalid character in key {key!r} (use '/' separators)")
    if key.startswith("/"):
        raise InvalidKey(f"key must be relative, got {key!r}")
    for seg in key.split("/"):
        if seg == "":
            raise InvalidKey(f"empty path segment in key {key!r}")
        if seg in (".", ".."):
            raise InvalidKey(f"'{seg}' segment not allowed in key {key!r}")
    return key
