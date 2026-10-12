"""Output class codes and the ESA WorldCover -> 4-class mapping."""

import numpy as np

OTHER, AGRICULTURAL, BUILT_UP, WATER = 0, 1, 2, 3
NODATA = 255

CLASS_NAMES = {
    OTHER: "Other",
    AGRICULTURAL: "Agricultural",
    BUILT_UP: "Built-up",
    WATER: "Water",
}
NUM_CLASSES = len(CLASS_NAMES)

# RGBA color table embedded in the class map; no-data is transparent.
CLASS_COLORS = {
    OTHER: (210, 190, 150, 255),
    AGRICULTURAL: (60, 170, 60, 255),
    BUILT_UP: (220, 30, 30, 255),
    WATER: (30, 100, 220, 255),
    NODATA: (0, 0, 0, 0),
}

# ESA WorldCover 2021 codes. Only cropland, built-up and permanent water get their
# own class; every other valid code is Other. 0 is WorldCover's no-data.
WORLDCOVER_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
WORLDCOVER_TO_CLASS = {code: OTHER for code in WORLDCOVER_CODES}
WORLDCOVER_TO_CLASS.update({40: AGRICULTURAL, 50: BUILT_UP, 80: WATER})

_LUT = np.full(256, NODATA, dtype=np.uint8)
for _code, _cls in WORLDCOVER_TO_CLASS.items():
    _LUT[_code] = _cls


def map_worldcover(worldcover: np.ndarray) -> np.ndarray:
    """Map a WorldCover raster to class codes; no-data and unknown codes become NODATA."""
    return _LUT[worldcover.astype(np.uint8)]
