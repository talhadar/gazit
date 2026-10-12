"""Offline end-to-end check: synthetic pixel table -> train -> bundle -> predict."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio

from conftest import (
    BAND_LAYOUT,
    TIF_NAME,
    synthetic_config,
    synthetic_image,
    write_synthetic_table,
    write_user_tif,
)
from landcover.bundle import load_bundle, save_bundle
from landcover.classes import NODATA
from landcover.dataset import sample_pixels
from landcover.features import FEATURE_NAMES, FEATURE_VERSION
from landcover.predict import predict_file
from landcover.train import train_model


def test_train_save_load_predict(tmp_path):
    rng = np.random.default_rng(0)
    cfg = synthetic_config(tmp_path)
    write_synthetic_table(cfg, rng)
    assert all(pq.read_schema(cfg.table_path).field(n).type == pa.float16() for n in FEATURE_NAMES)

    save_bundle(train_model(cfg), cfg.model_path)
    bundle = load_bundle(cfg.model_path)
    assert bundle.feature_version == FEATURE_VERSION
    assert bundle.feature_names == list(FEATURE_NAMES)
    assert bundle.booster.feature_name() == list(FEATURE_NAMES)
    assert bundle.band_layout == list(BAND_LAYOUT)

    dn, scl, labels = synthetic_image(rng, height=30, width=35)
    scl[:5, :] = 9  # cloud
    dn[:, -3:, :] = 0  # outside swath
    scl[-3:, :] = 4
    input_path = write_user_tif(tmp_path / TIF_NAME, dn, scl)
    output_path = tmp_path / "out" / "classes.tif"
    counts = predict_file(input_path, bundle, output_path)

    with rasterio.open(input_path) as src, rasterio.open(output_path) as out:
        assert out.crs == src.crs
        assert out.transform == src.transform
        assert (out.width, out.height) == (src.width, src.height)
        assert out.count == 1 and out.dtypes[0] == "uint8"
        assert out.nodata == NODATA
        written = out.read(1)

    assert counts == {int(k): int(v) for k, v in zip(*np.unique(written, return_counts=True))}
    assert (written[:5] == NODATA).all()
    assert (written[-3:] == NODATA).all()
    inner = written[5:-3]
    assert set(np.unique(inner)) <= {0, 1, 2, 3}
    assert (inner == labels[5:-3]).mean() > 0.95


def test_sample_pixels_caps_per_class_and_skips_masked():
    rng = np.random.default_rng(0)
    labels = np.array([[0, 0, 0, 1], [1, 2, NODATA, 3]], dtype=np.uint8)
    valid = np.ones_like(labels, dtype=bool)
    valid[1, 3] = False
    idx = sample_pixels(labels, valid, cap_per_class=2, rng=rng)
    picked = labels.ravel()[idx]
    assert (picked == 0).sum() == 2
    assert (picked == 1).sum() == 2
    assert (picked == 2).sum() == 1
    assert 3 not in picked and NODATA not in picked
