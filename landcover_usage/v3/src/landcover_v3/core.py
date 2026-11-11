"""Composite preview + v2 predict-command building (no HTTP here, so it is easy to test)."""
from __future__ import annotations

import json
import re
import shlex
import struct
import zlib
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[3]
V2_CONFIG = "v2/configs/single.yaml"
MONTH_RE = re.compile(r"_(\d{4})(\d{2})\.tif$")


def rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def list_composites() -> list[str]:
    return sorted(rel(p) for p in (ROOT / "data" / "composites").glob("*/*.tif"))


def list_runs() -> list[str]:
    """Trained v2 runs (newest first); a run is usable if it has model.txt + manifest.json."""
    runs = [p for p in (ROOT / "runs").glob("v2_*") if (p / "model.txt").exists() and (p / "manifest.json").exists()]
    return [rel(p) for p in sorted(runs, reverse=True)]


def list_refine_runs() -> list[str]:
    """Trained stage-2 (building vs. other human-made) runs, newest first."""
    runs = []
    for p in (ROOT / "runs").glob("v2b_*"):
        try:
            if (p / "model.txt").exists() and json.loads((p / "manifest.json").read_text()).get("kind") == "builtup_stage2":
                runs.append(p)
        except (OSError, ValueError):
            continue
    return [rel(p) for p in sorted(runs, reverse=True)]


def resolve_composite(path: str) -> Path:
    p = (ROOT / path).resolve()
    if p.suffix.lower() not in (".tif", ".tiff") or not p.is_file():
        raise ValueError(f"not a .tif file: {path}")
    return p


def png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) RGB or (H, W, 4) RGBA uint8 array as PNG (stdlib only)."""
    h, w, ch = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6 if ch == 4 else 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


def info(path: Path) -> dict:
    with rasterio.open(path) as src:
        m = MONTH_RE.search(path.name)
        return {"path": rel(path), "width": src.width, "height": src.height, "bands": src.count,
                "crs": str(src.crs), "month": int(m.group(2)) if m else None}


def preview_png(path: Path, max_size: int = 2400) -> bytes:
    """True-colour (B04,B03,B02 = bands 3,2,1) overview with a 2-98 percentile stretch."""
    with rasterio.open(path) as src:
        scale = min(1.0, max_size / max(src.width, src.height))
        shape = (max(1, round(src.height * scale)), max(1, round(src.width * scale)))
        data = src.read([3, 2, 1], out_shape=shape, resampling=rasterio.enums.Resampling.average).astype("float32")
    valid = (data > 0).any(axis=0)
    out = np.zeros((*shape, 3), np.uint8)
    if valid.any():
        lo, hi = np.percentile(data[:, valid], [2, 98])
        out = (np.clip((data - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
        out[~valid] = 0
    return png_bytes(np.ascontiguousarray(out))


def build_command(image: str, run: str, window: tuple[int, int, int, int], month: int | None = None,
                  confidence: str = "margin", config: str = V2_CONFIG, refine_run: str | None = None) -> str:
    col, row, w, h = window
    parts = ["v2/run.sh", "predict", "-c", config, "--run", run, "-i", image,
             "--window", str(col), str(row), str(w), str(h)]
    if month and not MONTH_RE.search(image):
        parts += ["-m", str(month)]
    if confidence in ("max", "margin"):
        parts += ["--confidence", confidence]
    if refine_run:
        parts += ["--refine-run", refine_run]
    return " ".join(shlex.quote(p) for p in parts)


def clamp_window(window, width: int, height: int) -> tuple[int, int, int, int]:
    col, row, w, h = (int(round(float(v))) for v in window)
    col, row = max(0, min(col, width - 1)), max(0, min(row, height - 1))
    return col, row, max(1, min(w, width - col)), max(1, min(h, height - row))


# ---- refined-prediction overlays (stage 2) -------------------------------------------------------------------

def resolve_refine_run(path: str) -> Path:
    p = (ROOT / path).resolve()
    if p.parent != (ROOT / "runs").resolve() or not p.name.startswith("v2b_") or not p.is_dir():
        raise ValueError(f"not a stage-2 run: {path}")
    return p


def list_layers(composite: str, refine_run: str) -> list[dict]:
    """Refined outputs of ``refine_run`` made from ``composite`` (full image or windows), newest first.
    ``window`` is [col, row, w, h] in full-resolution composite pixels, or None for the whole image."""
    out_dir = resolve_refine_run(refine_run) / "predictions_refined"
    stem = Path(composite).stem
    layers = []
    for p in sorted(out_dir.glob(f"{stem}*_building_proba.tif"), key=lambda q: q.stat().st_mtime, reverse=True):
        rest = p.name[len(stem):-len("_building_proba.tif")]
        if rest and not rest.startswith("_win"):
            continue  # another composite whose name merely starts with this stem
        man = p.with_name(p.name.replace("_building_proba.tif", "_refined.json"))
        window = None
        if man.exists():
            try:
                window = json.loads(man.read_text()).get("window")
            except ValueError:
                pass
        layers.append({"name": p.name, "window": window})
    return layers


def _layer_file(refine_run: str, name: str) -> Path:
    out_dir = resolve_refine_run(refine_run) / "predictions_refined"
    p = out_dir / name
    if Path(name).name != name or not name.endswith("_building_proba.tif") or not p.is_file():
        raise ValueError(f"not a refined layer: {name}")
    return p


def proba_rgba(p: np.ndarray) -> np.ndarray:
    """(h, w) uint8 percent building (255 = stage 2 did not run) -> RGBA: blue (other) to red (building)."""
    t = np.clip(p.astype(np.float32) / 100.0, 0, 1)
    rgba = np.zeros((*p.shape, 4), np.uint8)
    rgba[..., 0] = (40 + 215 * t).astype(np.uint8)
    rgba[..., 1] = (90 * (1 - np.abs(2 * t - 1))).astype(np.uint8)
    rgba[..., 2] = (215 - 175 * t).astype(np.uint8)
    rgba[..., 3] = np.where(p <= 100, 200, 0)
    return rgba


def layer_png(refine_run: str, name: str, kind: str = "proba", max_size: int = 2400) -> bytes:
    """RGBA overlay PNG of a refined layer: the building probability or the refined class map (its own colormap)."""
    if kind not in ("proba", "class"):
        raise ValueError("kind must be 'proba' or 'class'")
    p = _layer_file(refine_run, name)
    if kind == "class":
        p = p.with_name(name.replace("_building_proba.tif", "_refined_class.tif"))
        if not p.is_file():
            raise ValueError(f"missing class map for {name}")
    with rasterio.open(p) as src:
        scale = min(1.0, max_size / max(src.width, src.height))
        shape = (max(1, round(src.height * scale)), max(1, round(src.width * scale)))
        band = src.read(1, out_shape=shape, resampling=rasterio.enums.Resampling.nearest)
        cmap = src.colormap(1) if kind == "class" else None
    if kind == "proba":
        return png_bytes(np.ascontiguousarray(proba_rgba(band)))
    lut = np.zeros((256, 4), np.uint8)
    for k, v in cmap.items():
        lut[k] = v
    return png_bytes(np.ascontiguousarray(lut[band]))
