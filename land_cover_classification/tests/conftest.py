from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin

BAND_LAYOUT = ("B02", "B03", "B04", "B08", "SCL")
INVALID_SCL = (0, 1, 3, 8, 9, 10)
TIF_NAME = "S2C_MSIL2A_20260802T081611_N0512_R121_T36RXV_20260802T135020.tif"

# Raw DNs (offset included, baseline >= 04.00) of 4 spectrally distinct classes.
CLASS_DN = {
    0: (3500, 3800, 4200, 4500),  # bright bare soil
    1: (1300, 1600, 1400, 4500),  # vegetation
    2: (2400, 2500, 2600, 2700),  # grey built-up
    3: (1600, 1500, 1300, 1100),  # water
}


def write_user_tif(path: Path, dn: np.ndarray, scl: np.ndarray) -> Path:
    """Write a 5-band uint16 GeoTIFF shaped like the user's exports."""
    height, width = scl.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint16",
        count=5,
        width=width,
        height=height,
        crs="EPSG:32636",
        transform=from_origin(600000, 3500040, 10, 10),
    ) as dst:
        dst.write(np.concatenate([dn, scl[None]]).astype(np.uint16))
        dst.descriptions = BAND_LAYOUT
    return path


def synthetic_image(rng, height=40, width=48):
    """Random per-pixel classes rendered as noisy raw DNs, all SCL-valid."""
    labels = rng.integers(0, 4, size=(height, width)).astype(np.uint8)
    dn = np.zeros((4, height, width), dtype=np.uint16)
    for cls, values in CLASS_DN.items():
        for b, v in enumerate(values):
            dn[b][labels == cls] = v
    dn = (dn + rng.integers(-50, 50, size=dn.shape)).astype(np.uint16)
    scl = np.full((height, width), 4, dtype=np.uint8)
    return dn, scl, labels


def synthetic_config(tmp_path: Path):
    from landcover.config import Config

    return Config(
        seed=0,
        table_path=tmp_path / "pixels.parquet",
        model_path=tmp_path / "model.json",
        band_layout=BAND_LAYOUT,
        invalid_scl=INVALID_SCL,
        stac_url="",
        year=2021,
        max_scene_cloud=10,
        dates_per_chip=1,
        chip_size=40,
        min_valid_fraction=0.5,
        pixels_per_class_per_chip=10_000,
        num_boost_round=20,
        train_params={"min_data_in_leaf": 5},
    )


def write_synthetic_table(cfg, rng) -> None:
    from landcover.dataset import sample_pixels
    from landcover.features import FEATURE_NAMES, FEATURE_VERSION, compute_features, to_storage
    from landcover.imagery import normalize

    dn, scl, labels = synthetic_image(rng)
    scene = normalize(dn, scl, apply_offset=True, invalid_scl=INVALID_SCL)
    features = to_storage(compute_features(scene))
    idx = sample_pixels(labels, scene.valid, cfg.pixels_per_class_per_chip, rng)
    columns = {name: features[i].ravel()[idx] for i, name in enumerate(FEATURE_NAMES)}
    columns["label"] = labels.ravel()[idx]
    table = pa.table(columns).replace_schema_metadata({"feature_version": FEATURE_VERSION})
    pq.write_table(table, cfg.table_path)


@pytest.fixture(scope="session")
def trained_bundle(tmp_path_factory):
    """A small model trained on a synthetic pixel table."""
    from landcover.train import train_model

    cfg = synthetic_config(tmp_path_factory.mktemp("model"))
    write_synthetic_table(cfg, np.random.default_rng(0))
    return train_model(cfg)


@pytest.fixture
def band_layout():
    return BAND_LAYOUT


@pytest.fixture
def invalid_scl():
    return INVALID_SCL
