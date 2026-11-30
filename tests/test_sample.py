from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from tests.conftest import local, writing
import rasterio
from rasterio.transform import from_origin

from landcover import sample as S
from landcover.config import load_config
from landcover.features import feature_names
from landcover.paths import composite_path, label_codes_path, label_path

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
TILE, YEAR, H = "36RUV", 2021, 40
T = from_origin(500000, 3500000, 10, 10)


def _tif(path, arr, dtype, nodata=None):
    arr = arr if arr.ndim == 3 else arr[None]
    with writing(path) as p, rasterio.open(p, "w", driver="GTiff", dtype=dtype, count=arr.shape[0],
                                            height=arr.shape[1], width=arr.shape[2], crs="EPSG:32636",
                                            transform=T, nodata=nodata) as d:
        d.write(arr)


@pytest.fixture
def data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    quality = np.zeros((H, H), np.int16)
    quality[:, :5] = 2  # left strip: no valid month at all
    for m in range(1, 13):
        stack = rng.integers(100, 3000, (7, H, H)).astype(np.int16)
        stack[6] = quality
        _tif(composite_path(TILE, YEAR, m), stack, "int16")
    label = np.full((H, H), 255, np.uint8)
    label[:20] = 0
    label[20:30] = 1
    label[30:] = 3  # class 2 absent
    _tif(label_path(TILE, YEAR), label, "uint8", 255)
    codes = np.stack([label + 1, label + 2]).astype(np.uint8)
    _tif(label_codes_path(TILE, YEAR), codes, "uint8", 0)
    return label


def test_sample_part_contents(data):
    cfg = CFG.model_copy(update={"sampling": CFG.sampling.model_copy(update={"per_class_per_tile": 50})})
    t = pq.read_table(local(S.sample_tile(TILE, YEAR, cfg)))
    d = t.to_pydict()
    assert t.num_rows == 50 * 3  # classes 0,1,3 capped at 50 each; class 2 has no pixels
    assert set(d["label"]) == {0, 1, 3}
    assert min(d["col"]) >= 5  # zero-valid-month strip never sampled
    assert all(l == data[r, c] for l, r, c in zip(d["label"], d["row"], d["col"]))
    assert all(w == l + 1 for w, l in zip(d["worldcover_code"], d["label"]))
    assert all(e == l + 2 for e, l in zip(d["esri_code"], d["label"]))
    assert set(d["tile"]) == {TILE} and set(d["hand_label_id"]) == {0}
    for n in feature_names(cfg.features.groups):
        assert n in t.column_names


def test_same_seed_reproduces_and_seed_changes(data):
    lab = data
    valid = np.full(lab.shape, 12, np.uint8)
    a = S.draw_samples(lab, valid, [0, 1, 3], 30, 42, TILE)
    b = S.draw_samples(lab, valid, [0, 1, 3], 30, 42, TILE)
    c = S.draw_samples(lab, valid, [0, 1, 3], 30, 43, TILE)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_features_match_direct_computation(data):
    from landcover.features import compute_features
    cfg = CFG.model_copy(update={"sampling": CFG.sampling.model_copy(update={"per_class_per_tile": 5})})
    d = pq.read_table(local(S.sample_tile(TILE, YEAR, cfg))).to_pydict()
    r, c = d["row"][0], d["col"][0]
    stack = np.stack([rasterio.open(local(composite_path(TILE, YEAR, m))).read() for m in range(1, 13)])
    names, f = compute_features(stack, cfg.features.groups)
    for i, n in enumerate(names[:10]):
        assert d[n][0] == pytest.approx(float(f[r, c, i]), rel=1e-5, nan_ok=True)


def test_merge_idempotent(data):
    cfg = CFG.model_copy(update={"sampling": CFG.sampling.model_copy(update={"per_class_per_tile": 10})})
    out = S.build_sample_table([TILE], YEAR, cfg)
    assert pq.read_table(local(out)).num_rows == 30
    assert S.build_sample_table([TILE], YEAR, cfg) == out


def test_hand_labelled_pixels_get_quota_share_and_id(data):
    hand = np.zeros(data.shape, np.int32)
    hand[0:3, 10:20] = 9  # 30 class-0 pixels
    valid = np.full(data.shape, 12, np.uint8)
    idx = S.draw_samples(data, valid, [0], 40, 1, TILE, hand, hand_share=0.5)
    assert len(idx) == 40 and (hand.ravel()[idx] > 0).sum() == 20
    none = S.draw_samples(data, valid, [0], 40, 1, TILE, hand, hand_share=0.0)
    assert (hand.ravel()[none] > 0).sum() < 20
