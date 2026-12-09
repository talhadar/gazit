"""The 5 v3 classes: code, name and map colour. The single source of truth for the UI legend and rendering."""
from __future__ import annotations

from landcover_v3 import labels

NODATA = 255

CLASSES: tuple[dict, ...] = (
    {"code": labels.WATER, "name": "water", "color": (65, 105, 225)},
    {"code": labels.AGRICULTURAL, "name": "agricultural", "color": (124, 188, 70)},
    {"code": labels.BUILDING, "name": "building", "color": (200, 70, 60)},
    {"code": labels.OTHER_HUMAN_MADE, "name": "other_human_made", "color": (150, 100, 160)},
    {"code": labels.OTHER, "name": "other", "color": (190, 175, 130)},
)
NAMES = {c["code"]: c["name"] for c in CLASSES}
COLOURS = {c["code"]: c["color"] for c in CLASSES}


def legend() -> list[dict]:
    return [{"code": c["code"], "name": c["name"], "color": list(c["color"])} for c in CLASSES]
