"""UI preferences kept in ``<data>/ui_settings.json``: today only the last results parent folder.

A missing, unreadable or corrupt file means "no preference"; writes are atomic like job.json.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

KEY = "last_output_parent"


def read_last_output_parent(path: Path) -> str | None:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    val = obj.get(KEY) if isinstance(obj, dict) else None
    return val if isinstance(val, str) and val else None


def write_last_output_parent(path: Path, value: str | None) -> None:
    """Remember ``value`` (an absolute folder), or clear the preference with ``None``. Never raises on I/O errors."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".ui_settings-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({KEY: value}, f, indent=2)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        pass    # a preference that can't be saved must never fail the job that was just created
