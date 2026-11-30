import json
from pathlib import Path

import numpy as np
from tests.conftest import make_run
import pytest
import rasterio
from rasterio.transform import from_origin

from landcover.backends import get_backend
from landcover.config import load_config
from landcover_v2.features import (HALO, compute_patches, compute_window, feature_names, required_halo)
from landcover_v2.predict import check_manifest, infer_month, predict_image
from landcover_v2.sample import patch_features

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "single.yaml")
G = list(CFG.features.groups)


def rand_img(h, w, seed=0, invalid=0.1):
    rng = np.random.default_rng(seed)
    img = rng.integers(200, 3000, (7, h, w)).astype(np.int16)
    img[6] = (rng.random((h, w)) < invalid) * 2  # quality 2 = nodata
    return img


def test_names_and_halo():
    names = feature_names(G)
    assert len(names) == len(set(names)) == 38 and names[-1] == "month"
    assert required_halo(G) == HALO == 15 and required_halo(["single_bands", "single_month"]) == 0
    with pytest.raises(ValueError):
        feature_names(["temporal_stats"])


def test_month_feature_and_validation():
    n, f = compute_window(rand_img(4, 4), 7, G)
    assert (f[..., n.index("month")] == 7).all()
    with pytest.raises(ValueError):
        compute_window(rand_img(4, 4), 13, G)


def test_nodata_pixel_gives_nan_spectral_features():
    img = rand_img(6, 6, invalid=0)
    img[6, 2, 3] = 2
    n, f = compute_window(img, 1, G)
    assert np.isnan(f[2, 3, n.index("B08")]) and not np.isnan(f[2, 4, n.index("B08")])


def test_patches_equal_window_features():
    """Sampling (patches) and prediction (windows) must produce the same numbers, edges included."""
    img = rand_img(70, 90)
    pad = np.zeros((7, 70 + 2 * HALO, 90 + 2 * HALO), np.int16)
    pad[6] = 2
    pad[:, HALO:-HALO, HALO:-HALO] = img
    _, win = compute_window(pad, 5, G)
    win = win[HALO:-HALO, HALO:-HALO]
    rows = np.array([0, 0, 69, 69, 35, 12, 50])
    cols = np.array([0, 89, 0, 89, 45, 80, 3])
    off = np.arange(-HALO, HALO + 1)
    patches = pad[:, (rows + HALO)[:, None, None] + off[None, :, None], (cols + HALO)[:, None, None] + off[None, None, :]]
    _, pf = compute_patches(patches, 5, G)
    np.testing.assert_allclose(pf, win[rows, cols], rtol=1e-4, atol=1e-5, equal_nan=True)


def test_patch_features_from_file_match_window(tmp_path):
    img = rand_img(60, 80, seed=3)
    p = tmp_path / "T_202103.tif"
    with rasterio.open(p, "w", driver="GTiff", height=60, width=80, count=7, dtype="int16") as d:
        d.write(img)
    rows, cols = np.array([59, 0, 30, 30, 7]), np.array([0, 79, 40, 41, 66])
    _, f = patch_features(p, rows, cols, 3, G)
    pad = np.zeros((7, 60 + 2 * HALO, 80 + 2 * HALO), np.int16)
    pad[6] = 2
    pad[:, HALO:-HALO, HALO:-HALO] = img
    _, win = compute_window(pad, 3, G)
    np.testing.assert_allclose(f, win[HALO:-HALO, HALO:-HALO][rows, cols], rtol=1e-4, atol=1e-5, equal_nan=True)


def _fake_run(tmp_path):
    names = feature_names(G)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(names))).astype(np.float32)
    y = rng.integers(0, 4, 400)
    be = get_backend("lightgbm")
    model = be.fit(be.full_params({"num_leaves": 7}, 4, 0), X, y, rounds=5)
    mdir = tmp_path / "model"
    mdir.mkdir()
    manifest = {"kind": "single_image", "backend": "lightgbm", "model_file": model.save(mdir),
                "features": names, "classes": CFG.classes.names, "nodata": 255}
    run = make_run("run", manifest, {"model.txt": (mdir / "model.txt").read_bytes()})
    return run, manifest


def _write_image(path, h=50, w=70):
    img = rand_img(h, w, seed=9)
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=7, dtype="int16",
                       crs="EPSG:32636", transform=from_origin(500000, 3500000, 10, 10)) as d:
        d.write(img)
    return img


def test_predict_image_full_and_window(tmp_path):
    run, manifest = _fake_run(tmp_path)
    check_manifest(manifest, CFG)
    img_p = tmp_path / "36RXV_202106.tif"
    img = _write_image(img_p)
    assert infer_month(img_p) == 6
    out = predict_image(img_p, CFG, run, workers=1, block=32, confidence="margin")
    assert out.kind == "predictions" and out.key == "run/single/36RXV_202106_class.tif"
    with out.read() as lp, rasterio.open(lp) as d:
        full = d.read(1)
    assert full.shape == (50, 70)
    nodata = img[6] >= 2
    assert (full[nodata] == 255).all() and (full[~nodata] < 4).all()
    for suffix in ("proba", "confidence"):
        assert out.sibling(out.name.replace("class", suffix)).exists()
    # a window gives the same labels as the same area of the full prediction (halo uses real neighbours)
    out_w = predict_image(img_p, CFG, run, window=(20, 10, 30, 25), workers=1, block=16)
    with out_w.read() as lp, rasterio.open(lp) as d:
        win = d.read(1)
        assert d.transform.c == 500000 + 20 * 10 and d.transform.f == 3500000 - 10 * 10
    np.testing.assert_array_equal(win, full[10:35, 20:50])


def test_predict_rejects_bad_inputs(tmp_path):
    run, _ = _fake_run(tmp_path)
    img_p = tmp_path / "scene.tif"
    _write_image(img_p)
    with pytest.raises(ValueError, match="infer the month"):
        predict_image(img_p, CFG, run)
    with pytest.raises(ValueError, match="outside"):
        predict_image(img_p, CFG, run, month=3, window=(60, 0, 30, 10))
    bad = (run / "manifest.json").read_json()
    bad["kind"] = "annual"
    with pytest.raises(ValueError, match="single-image"):
        check_manifest(bad, CFG)


GF = [*G, "single_fine"]


def test_fine_group_names_and_halo():
    names = feature_names(GF)
    fine = [n for n in names if n.startswith("fine_")]
    assert len(fine) == 11 and len(names) == len(set(names)) == 38 + 11
    assert names[:38] == feature_names(G)  # stage-1 feature order is untouched
    assert required_halo(["single_fine"]) == 3 <= HALO
    assert required_halo(GF) == HALO  # fits inside the existing halo


def test_fine_patches_equal_window_features():
    """The fine group's window and patch implementations agree, borders and nodata included."""
    for groups in (GF, ["single_fine"]):
        halo = required_halo(groups)
        img = rand_img(40, 50, seed=4, invalid=0.15)
        pad = np.zeros((7, 40 + 2 * halo, 50 + 2 * halo), np.int16)
        pad[6] = 2
        pad[:, halo:-halo, halo:-halo] = img
        n, win = compute_window(pad, 5, groups)
        win = win[halo:-halo, halo:-halo]
        rows = np.array([0, 0, 39, 39, 20, 7, 33, 1])
        cols = np.array([0, 49, 0, 49, 25, 40, 2, 48])
        off = np.arange(-halo, halo + 1)
        patches = pad[:, (rows + halo)[:, None, None] + off[None, :, None],
                      (cols + halo)[:, None, None] + off[None, None, :]]
        n2, pf = compute_patches(patches, 5, groups)
        assert n == n2
        np.testing.assert_allclose(pf, win[rows, cols], rtol=1e-4, atol=1e-4, equal_nan=True)
        assert np.isfinite(pf).any()


def test_fine_values_on_known_image():
    img = np.full((7, 9, 9), 2000, np.int16)
    img[6] = 0
    img[3, :, 4:] = 3000          # B08 vertical step edge between columns 3 and 4
    img[3, 4, 4] = 500            # one shadow-like pixel
    names, f = compute_window(img, 1, ["single_fine"])
    at = lambda name, r, c: f[r, c, names.index(name)]  # noqa: E731
    assert at("fine_range3_B08", 2, 1) == 0 and at("fine_range3_B04", 4, 4) == 0
    assert at("fine_range3_B08", 4, 3) == 2500            # sees 500 and 3000 in its 3x3
    assert at("fine_grad_mean3", 2, 1) == 0 and at("fine_grad_mean3", 2, 3) > 0
    assert at("fine_shadow5", 4, 4) == pytest.approx(1 / 25)


GC = [*GF, "single_context"]


def test_context_group_names_and_halo():
    names = feature_names(GC)
    ctx = [n for n in names if n.startswith("ctx_")]
    assert len(ctx) == len(set(ctx)) and len(ctx) > 10
    assert names[:len(feature_names(GF))] == feature_names(GF)
    assert required_halo(["single_context"]) == 20 and required_halo(GC) == 20


def test_context_patches_equal_window_features():
    for groups in (GC, ["single_context"]):
        halo = required_halo(groups)
        img = rand_img(60, 70, seed=6, invalid=0.1)
        pad = np.zeros((7, 60 + 2 * halo, 70 + 2 * halo), np.int16)
        pad[6] = 2
        pad[:, halo:-halo, halo:-halo] = img
        n, win = compute_window(pad, 5, groups)
        win = win[halo:-halo, halo:-halo]
        rows = np.array([0, 0, 59, 59, 30, 7, 50, 1])
        cols = np.array([0, 69, 0, 69, 35, 60, 2, 68])
        off = np.arange(-halo, halo + 1)
        patches = pad[:, (rows + halo)[:, None, None] + off[None, :, None],
                      (cols + halo)[:, None, None] + off[None, None, :]]
        n2, pf = compute_patches(patches, 5, groups)
        assert n == n2
        np.testing.assert_allclose(pf, win[rows, cols], rtol=1e-3, atol=1e-3, equal_nan=True)


def test_temporal_features_known_values():
    from landcover_v2.features import TEMPORAL_NAMES, temporal_features
    st = np.zeros((12, 7, 2, 1), np.int16)
    st[:, 3] = 3000; st[:, 4] = 3000            # B08 = B11 -> NDBI 0
    st[:, 2] = 1000                             # B04 -> NDVI 0.5 (veg)
    st[:6, 2, 1, 0] = 3000                      # pixel 1: NDVI 0 for 6 months (bare-like)
    st[6:, 6, 1, 0] = 2                         # pixel 1: last 6 months invalid
    names, f = temporal_features(st)
    assert names == TEMPORAL_NAMES and f.shape == (2, 1, len(names))
    g = lambda i, n: f[i, 0, names.index(n)]  # noqa: E731
    assert g(0, "tmp_ndvi_median") == 0.5 and g(0, "tmp_veg_frac") == 1 and g(0, "tmp_n_valid") == 12
    assert g(1, "tmp_n_valid") == 6 and g(1, "tmp_bare_frac") == 1 and g(1, "tmp_ndvi_max") == 0


def test_predict_classes_only_writes_just_the_class_map(tmp_path):
    run, _ = _fake_run(tmp_path)
    img_p = tmp_path / "36RXV_202106.tif"
    _write_image(img_p)
    full = predict_image(img_p, CFG, run, workers=1, block=32, out_dir=tmp_path / "full")
    out = predict_image(img_p, CFG, run, workers=1, block=32, out_dir=tmp_path / "co", classes_only=True)
    assert out.local_path() == tmp_path / "co" / "36RXV_202106_class.tif"
    assert sorted(r.name for r in out.parent.list().objects) == [out.name]
    with out.read() as la, full.read() as lb, rasterio.open(la) as a, rasterio.open(lb) as b:
        np.testing.assert_array_equal(a.read(1), b.read(1))
    # an existing class map is enough to skip when no probabilities are wanted
    assert predict_image(img_p, CFG, run, out_dir=tmp_path / "co", classes_only=True).uri == out.uri
    with pytest.raises(ValueError):
        predict_image(img_p, CFG, run, out_dir=tmp_path / "x", classes_only=True, confidence="max")
