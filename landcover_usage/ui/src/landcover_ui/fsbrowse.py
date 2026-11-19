"""Folder browser behind the Results folder dialog: list subfolders, offer shortcuts, create a folder.

Local-only by design: the routes that call this refuse non-loopback clients (see :func:`is_loopback`).
Folders only, never files; hidden and well-known system folders are left out.
"""
from __future__ import annotations

import ipaddress
import os
import string
import subprocess
import sys
from pathlib import Path

SYSTEM_NAMES = {
    "$recycle.bin", "system volume information", "recovery", "config.msi", "msocache", "documents and settings",
    "windows", "perflogs",
    "proc", "sys", "dev", "lost+found", "snap",
    ".spotlight-v100", ".trashes", ".fseventsd", ".documentrevisions-v100", ".temporaryitems",
}
RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_BAD_CHARS = set('<>:"|?*\\/\0')
MAX_NAME = 255


class FsError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def is_loopback(host: str | None) -> bool:
    """True for 127.0.0.0/8, ::1, IPv4-mapped loopback and the name ``localhost``; False for anything else."""
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _is_hidden(entry: os.DirEntry) -> bool:
    name = entry.name
    if name.startswith(".") or name.lower() in SYSTEM_NAMES:
        return True
    if sys.platform == "win32":
        try:
            import stat
            attrs = entry.stat(follow_symlinks=False).st_file_attributes
            return bool(attrs & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM))
        except (OSError, AttributeError):
            return False
    return False


def shortcuts(data_dir: Path) -> list[dict]:
    """Home, the project's data folder, drives or mounted volumes, and the filesystem root."""
    out: list[dict] = []
    seen: set[str] = set()

    def add(label: str, path: Path) -> None:
        try:
            p = path.resolve()
        except OSError:
            return
        if str(p) in seen or not p.is_dir():
            return
        seen.add(str(p))
        out.append({"label": label, "path": str(p)})

    add("Home", Path.home())
    add("Data folder", data_dir)
    if sys.platform == "win32":
        for letter in string.ascii_uppercase:
            add(f"{letter}:", Path(f"{letter}:\\"))
    else:
        vols = Path("/Volumes")
        if sys.platform == "darwin" and vols.is_dir():
            try:
                for v in sorted(vols.iterdir(), key=lambda p: p.name.lower()):
                    add(v.name, v)
            except OSError:
                pass
        add("Computer" if sys.platform != "darwin" else "Macintosh HD (root)", Path("/"))
    return out


def list_dirs(path: str | None, data_dir: Path) -> dict:
    """Resolved path, parent, sorted subfolder names and shortcuts. An unreadable folder sets ``error`` (not a 5xx)."""
    raw = (path or "").strip()
    if not raw:
        p = Path.home()
    else:
        p = Path(raw)
        if not p.is_absolute():
            raise FsError(422, "the path must be absolute")
    try:
        p = p.resolve()
    except (OSError, RuntimeError, ValueError):
        raise FsError(422, "that path cannot be resolved")
    parent = None if p.parent == p else str(p.parent)
    res = {"path": str(p), "parent": parent, "dirs": [], "error": None, "shortcuts": shortcuts(data_dir)}
    if not p.exists():
        res["error"] = "folder not found"
        return res
    if not p.is_dir():
        res["error"] = "not a folder"
        return res
    try:
        names = []
        with os.scandir(p) as it:
            for e in it:
                try:
                    if e.is_dir() and not _is_hidden(e):
                        names.append(e.name)
                except OSError:
                    continue
        res["dirs"] = sorted(names, key=lambda n: (n.lower(), n))
    except PermissionError:
        res["error"] = "permission denied: this folder cannot be read"
    except OSError as e:
        res["error"] = f"this folder cannot be read ({e.strerror or type(e).__name__})"
    return res


def check_name(name: object) -> str:
    """A single folder name: no separators, not empty, not reserved. Returns the stripped name or raises FsError(422)."""
    if not isinstance(name, str) or not name.strip():
        raise FsError(422, "enter a folder name")
    n = name.strip()
    if any(c in _BAD_CHARS for c in n) or any(ord(c) < 32 for c in n):
        raise FsError(422, "a folder name cannot contain / \\ : * ? \" < > |")
    if n in (".", "..") or n.strip(". ") == "":
        raise FsError(422, "that is not a usable folder name")
    if n.endswith((".", " ")):
        raise FsError(422, "a folder name cannot end with a dot or a space")
    if n.split(".")[0].lower() in RESERVED_NAMES:
        raise FsError(422, f"'{n}' is a reserved name")
    if len(n) > MAX_NAME:
        raise FsError(422, "that name is too long")
    return n


def make_dir(parent: object, name: object) -> str:
    """Create ``parent/name`` (the parent must exist) and return its resolved path."""
    n = check_name(name)
    if not isinstance(parent, str) or not parent.strip() or not Path(parent).is_absolute():
        raise FsError(422, "the parent path must be absolute")
    try:
        par = Path(parent).resolve()
    except (OSError, RuntimeError, ValueError):
        raise FsError(422, "the parent folder cannot be resolved")
    if not par.is_dir():
        raise FsError(422, "the parent folder does not exist")
    target = par / n
    if target.exists():
        raise FsError(422, f"'{n}' already exists here")
    try:
        target.mkdir()
    except PermissionError:
        raise FsError(422, "permission denied: cannot create a folder here")
    except OSError as e:
        raise FsError(422, f"cannot create the folder ({e.strerror or type(e).__name__})")
    return str(target.resolve())


def open_in_file_manager(folder: Path) -> None:
    """Open ``folder`` in Finder / Explorer / the desktop's file manager. The caller supplies a stored path, never client input."""
    if sys.platform == "darwin":
        cmd = ["open", str(folder)]
    elif sys.platform.startswith("win"):
        cmd = ["explorer", str(folder)]
    else:
        cmd = ["xdg-open", str(folder)]
    try:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        raise FsError(500, f"could not open the file manager: {e.strerror or e}")
