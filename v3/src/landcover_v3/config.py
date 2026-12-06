"""v3 config: the tile sets, the training window and the compositing rules (validated YAML)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .grid import known_tiles

TILE_RE = re.compile(r"^\d{2}[C-HJ-NP-X][A-HJ-NP-Z]{2}$")
MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


def validate_tile(tile: str) -> str:
    if not TILE_RE.match(tile):
        raise ValueError(f"invalid MGRS tile code: {tile!r}")
    if tile not in known_tiles():
        raise ValueError(f"tile {tile!r} is not in the tile grid")
    return tile


def parse_month(s: str) -> tuple[int, int]:
    """'2026-01' -> (2026, 1)."""
    m = MONTH_RE.match(s)
    if not m:
        raise ValueError(f"invalid month {s!r}: expected YYYY-MM")
    return int(m[1]), int(m[2])


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tiles(_Strict):
    train: list[str]
    holdout: list[str]
    gaza: list[str] = []   # visual-check tile: built like the others, never trained on or scored

    @field_validator("train", "holdout", "gaza")
    @classmethod
    def _tiles(cls, v: list[str]) -> list[str]:
        return [validate_tile(t) for t in v]

    @model_validator(mode="after")
    def _disjoint(self) -> "Tiles":
        groups = {"train": self.train, "holdout": self.holdout, "gaza": self.gaza}
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = set(groups[a]) & set(groups[b])
                if overlap:
                    raise ValueError(f"tiles in both {a} and {b}: {sorted(overlap)}")
        return self

    @property
    def all(self) -> list[str]:
        return [*self.train, *self.holdout, *self.gaza]


class Window(_Strict):
    """Inclusive month range of the imagery, e.g. 2025-12 .. 2026-11."""
    start: str
    end: str

    @model_validator(mode="after")
    def _check(self) -> "Window":
        if parse_month(self.start) > parse_month(self.end):
            raise ValueError("window start is after end")
        return self

    def months(self) -> list[tuple[int, int]]:
        (y, m), end = parse_month(self.start), parse_month(self.end)
        out = []
        while (y, m) <= end:
            out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out

    def years(self) -> list[int]:
        return sorted({y for y, _ in self.months()})


class Compositing(_Strict):
    scl_bad: list[int]
    scl_valid: list[int]
    dilate_classes: list[int]
    dilation_px_20m: int

    @model_validator(mode="after")
    def _check(self) -> "Compositing":
        if set(self.scl_bad) & set(self.scl_valid):
            raise ValueError("scl_bad and scl_valid overlap")
        if not set(self.dilate_classes) <= set(self.scl_bad):
            raise ValueError("dilate_classes must be a subset of scl_bad")
        if self.dilation_px_20m < 0:
            raise ValueError("dilation_px_20m must be >= 0")
        return self


class Config(_Strict):
    tiles: Tiles
    window: Window
    compositing: Compositing

    def tile_months(self, tiles: list[str] | None = None,
                    months: list[tuple[int, int]] | None = None) -> list[tuple[str, int, int]]:
        """Every ``(tile, year, month)`` of the window (optionally restricted), tile-major."""
        in_window = self.window.months()
        sel_tiles = tiles if tiles is not None else self.tiles.all
        sel_months = months if months is not None else in_window
        outside = [f"{y}-{m:02d}" for y, m in sel_months if (y, m) not in in_window]
        if outside:
            raise ValueError(f"months outside the window {self.window.start}..{self.window.end}: {outside}")
        unknown = [t for t in sel_tiles if t not in self.tiles.all]
        if unknown:
            raise ValueError(f"tiles not in the config: {unknown}")
        wanted = set(sel_months)
        return [(t, y, m) for t in sel_tiles for y, m in in_window if (y, m) in wanted]

    def hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        return Config.model_validate(yaml.safe_load(f))
