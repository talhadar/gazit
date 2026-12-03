import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from landcover_v3.config import Config  # noqa: E402
from landcover.storage import Ref  # noqa: E402


def local(ref: Ref) -> Path:
    """The real file behind a ref on the all-local test storage."""
    p = ref.backend.local_path(ref._full)
    assert p is not None, f"{ref} is not on local storage"
    return p


URL = "https://api.ohsome.org/v1/elements/geometry"
BBOX = (34.0, 31.0, 35.0, 32.0)


def make_cfg(**osm) -> Config:
    return Config.model_validate({
        "year": 2021, "tiles": {"train": ["36RUV"], "holdout": ["40RCN"]},
        "classes": {"codes": {"water": 0, "agricultural": 1, "building": 2, "other_human_made": 3, "other": 4}},
        "osm": {"snapshot": "2021-07-01", "retries": 2, **osm}})


def feat(osm_id: str, x=34.1, y=31.1):
    d = 0.001
    ring = [[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]
    return {"type": "Feature", "properties": {"@osmId": osm_id}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def collection(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_check_downloads(monkeypatch):
    """WorldCover / Esri are never downloaded in tests: by default both maps are empty (no pixel is vetoed)."""
    import landcover_v3.labels as labels
    monkeypatch.setattr(labels, "read_check_codes",
                        lambda tile, grid, cfg: {"worldcover": np.zeros(grid.shape, np.uint8), "esri": np.zeros(grid.shape, np.uint8)})
