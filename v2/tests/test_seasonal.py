import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin

from landcover.config import load_config
from landcover.paths import composite_path, label_codes_path, label_path
from landcover.runs import read_manifest
from landcover.sample import sample_key
from landcover_v2 import seasonal as S
from landcover_v2.features import HALO
from landcover_v2.predict import predict_image
from landcover_v2.seasonal_predict import check_seasonal_manifest
from landcover_v2.seasonal_sample import build_sample_table, sample_tile
from landcover_v2.train import feature_names, train_model
from tests.conftest import local, writing

CONF = Path(__file__).resolve().parents[1] / "configs"
SEASONAL = load_config(CONF / "seasonal.yaml")
SINGLE = load_config(CONF / "single.yaml")
G, OFFS = list(SEASONAL.features.groups), SEASONAL.seasonal.lag_offsets
H, W, YEAR = 36, 44, 2021
T = from_origin(500000, 3500000, 10, 10)


def rand_img(h, w, seed, invalid=0.1):
    rng = np.random.default_rng(seed)
    img = rng.integers(200, 3000, (7, h, w)).astype(np.int16)
    img[6] = (rng.random((h, w)) < invalid) * 2
    return img


# ---- config ----------------------------------------------------------------------------------------------

def test_seasonal_config_validated_and_part_of_the_fingerprint():
    assert OFFS == [3, 6, 9] and SINGLE.seasonal is None
    for bad in ([], [3, 3], [4], [12]):
        with pytest.raises(ValueError):
            S_cfg = SEASONAL.model_dump()
            S_cfg["seasonal"]["lag_offsets"] = bad
            type(SEASONAL).model_validate(S_cfg)
    assert sample_key(SEASONAL) != sample_key(SINGLE)
    other_seed = SEASONAL.model_copy(update={"seasonal": SEASONAL.seasonal.model_copy(update={"phase_seed": 7})})
    other_lags = SEASONAL.model_copy(update={"seasonal": SEASONAL.seasonal.model_copy(update={"lag_offsets": [3, 6]})})
    other_drop = SEASONAL.model_copy(update={"seasonal": SEASONAL.seasonal.model_copy(update={"lag_dropout": 0.3})})
    assert len({sample_key(c) for c in (SEASONAL, other_seed, other_lags, other_drop)}) == 4
    for bad in (-0.1, 1.0):
        d = SEASONAL.model_dump()
        d["seasonal"]["lag_dropout"] = bad
        with pytest.raises(ValueError):
            type(SEASONAL).model_validate(d)
    assert SEASONAL.hash() != SINGLE.hash() != other_seed.hash()


def test_single_image_fingerprints_ignore_the_seasonal_section():
    dump = SINGLE.model_dump(mode="json")
    assert "seasonal" in dump and dump["seasonal"] is None
    import hashlib
    payload = json.dumps({k: v for k, v in dump.items() if k not in ("evaluation", "seasonal")}, sort_keys=True,
                         separators=(",", ":"))
    assert SINGLE.hash() == hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---- month sets ------------------------------------------------------------------------------------------

def test_phase_assignment_is_deterministic_balanced_and_covers_all_months():
    tiles = SEASONAL.tiles.train
    a = S.assign_phases(tiles, 42)
    assert a == S.assign_phases(list(reversed(tiles)), 42)
    sizes = sorted(sum(1 for p in a.values() if p == k) for k in range(3))
    assert sizes == [4, 4, 5]
    assert sorted(m for p in set(a.values()) for m in S.phase_months(p)) == list(range(1, 13))
    for k in range(3):   # regions (UTM zones) are mixed in every set
        assert len({t[:2] for t, p in a.items() if p == k}) >= 2
    assert any(S.assign_phases(tiles, s) != a for s in range(1, 6))
    with pytest.raises(ValueError):
        S.assign_phases(tiles[:2], 42)


def test_lags_wrap_within_the_year():
    assert [S.lag_month(1, k) for k in (3, 6, 9)] == [10, 7, 4]
    assert [S.lag_month(12, k) for k in (3, 6, 9)] == [9, 6, 3]
    for p in range(3):
        months = set(S.phase_months(p))
        assert all(S.lag_month(m, k) in months for m in months for k in (3, 6, 9))


def test_lag_months_validated_with_one_month_fallback():
    ok = [Path(f"T_2021{m:02d}.tif") for m in (10, 7, 4)]
    assert S.check_lag_months(Path("T_202201.tif"), ok, 1, OFFS) == ["202110", "202107", "202104"]
    near = [Path("T_202109.tif"), Path("T_202107.tif"), Path("T_202105.tif")]    # M-4 and M-8 fall back
    S.check_lag_months(Path("T_202201.tif"), near, 1, OFFS)
    with pytest.raises(ValueError, match="expects 6"):
        S.check_lag_months(Path("T_202201.tif"), [ok[0], Path("T_202105.tif"), ok[2]], 1, OFFS)
    with pytest.raises(ValueError, match="needs 3 lag"):
        S.check_lag_months(Path("T_202201.tif"), ok[:2], 1, OFFS)
    S.check_lag_months(Path("anchor.tif"), [Path("a_10.tif")] * 0 + [Path("a_202110.tif")] * 3, 1, OFFS[:1] * 3)


# ---- features --------------------------------------------------------------------------------------------

def test_names_and_order():
    names = feature_names(SEASONAL)
    assert len(names) == len(set(names)) == 38 + 27 + 11 + 2 == 78
    assert names[:38] == feature_names(SINGLE) and names[38] == "lag3_B02" and names[-2:] == S.DELTA_NAMES
    with pytest.raises(ValueError):
        S.split_groups(["single_temporal"])


def test_patches_equal_window_features():
    """Sampling (patches) and prediction (windows) give the same numbers for a pixel, lag-invalid pixels included."""
    anchor, lags = rand_img(60, 70, 1), [rand_img(60, 70, s, invalid=0.3) for s in (2, 3, 4)]

    def padded(a):
        out = np.zeros((7, 60 + 2 * HALO, 70 + 2 * HALO), np.int16)
        out[6] = 2
        out[:, HALO:-HALO, HALO:-HALO] = a
        return out
    names, win = S.compute_window(padded(anchor), [padded(x) for x in lags], 5, G, OFFS)
    win = win[HALO:-HALO, HALO:-HALO]
    rows, cols = np.array([0, 0, 59, 59, 30, 12, 50]), np.array([0, 69, 0, 69, 45, 60, 3])
    off = np.arange(-HALO, HALO + 1)
    pa_ = padded(anchor)
    patches = pa_[:, (rows + HALO)[:, None, None] + off[None, :, None], (cols + HALO)[:, None, None] + off[None, None, :]]
    n2, pf = S.compute_patches(patches, [x[:, rows, cols] for x in lags], 5, G, OFFS)
    assert names == n2 == feature_names(SEASONAL)
    np.testing.assert_allclose(pf, win[rows, cols], rtol=1e-4, atol=1e-5, equal_nan=True)
    assert np.isnan(pf).any()   # some lag-invalid pixels exercised the NaN path


def test_lag_features_values_and_nan_when_lag_invalid():
    anchor = np.full((7, 2, 2), 2000, np.int16)
    anchor[6] = 0
    lags = [anchor.copy() for _ in OFFS]
    lags[0][2] = 500                     # lag 3: B04 low -> NDVI high at every pixel
    lags[1][6, 0, 0] = 2                 # lag 6 invalid at pixel (0,0)
    names, f = S.compute_window(anchor, lags, 3, ["single_bands", "seasonal_lags", "seasonal_temporal"], OFFS)
    at = lambda n, r, c: f[r, c, names.index(n)]  # noqa: E731
    assert np.isnan(at("lag6_B04", 0, 0)) and at("lag6_B04", 0, 1) == 2000 and at("lag3_B04", 1, 1) == 500
    assert at("tmp_ndvi_vs_lag_max", 1, 1) < 0          # anchor NDVI 0 vs lag max (lag 3 is green)
    assert at("tmp_ndvi_vs_lag_min", 1, 1) == 0          # a lag has the anchor's NDVI
    assert at("tmp_n_valid", 0, 0) == 3 and at("tmp_n_valid", 0, 1) == 4


def test_deltas_nan_when_no_lag_is_valid_and_stats_use_valid_images_only():
    anchor = np.full((7, 1, 2), 2000, np.int16)
    anchor[6] = 0
    lags = [anchor.copy() for _ in OFFS]
    for x in lags:
        x[6, 0, 0] = 2                   # every lag invalid at pixel (0,0)
    lags[0][6, 0, 1] = 2                 # only lag 3 invalid at pixel (0,1)
    names, f = S.compute_window(anchor, lags, 3, ["seasonal_lags", "seasonal_temporal"], OFFS)
    at = lambda n, c: f[0, c, names.index(n)]  # noqa: E731
    assert np.isnan(at("tmp_ndvi_vs_lag_max", 0)) and np.isnan(at("tmp_ndvi_vs_lag_min", 0))
    assert at("tmp_n_valid", 0) == 1 and not np.isnan(at("tmp_ndvi_median", 0))   # the anchor alone
    assert at("tmp_n_valid", 1) == 3 and not np.isnan(at("tmp_ndvi_vs_lag_max", 1))


def test_lag_images_get_no_spatial_texture():
    names = feature_names(SEASONAL)
    lag_names = [n for n in names if n.startswith("lag")]
    assert len(lag_names) == 27 and all(n.split("_", 1)[1] in S.POINT_NAMES for n in lag_names)


# ---- sampling, training, prediction ------------------------------------------------------------------------

TILES = ["36RUV", "36SXA", "36RYV"]


def _tif(path, arr, dtype, nodata=None):
    arr = arr if arr.ndim == 3 else arr[None]
    with writing(path) as p, rasterio.open(p, "w", driver="GTiff", dtype=dtype, count=arr.shape[0], height=arr.shape[1],
                                            width=arr.shape[2], crs="EPSG:32636", transform=T, nodata=nodata) as d:
        d.write(arr)


@pytest.fixture
def cfg():
    return SEASONAL.model_copy(update={
        "tiles": SEASONAL.tiles.model_copy(update={"train": TILES, "holdout": []}),
        "sampling": SEASONAL.sampling.model_copy(update={"per_class_per_tile": 80, "hand_label_share": 0.0}),
        "seasonal": SEASONAL.seasonal.model_copy(update={"lag_dropout": 0.0})})


@pytest.fixture
def data(cfg):
    """Composites ONLY for each tile's own 4 phase months."""
    phases = S.assign_phases(TILES, cfg.seasonal.phase_seed)
    label = np.full((H, W), 255, np.uint8)
    label[:9], label[9:18], label[18:27], label[27:] = 0, 1, 2, 3
    for i, t in enumerate(TILES):
        for m in S.phase_months(phases[t]):
            img = rand_img(H, W, 10 * i + m, invalid=0.0)
            img[6, :, :4] = 2                       # left strip never valid
            _tif(composite_path(t, YEAR, m), img, "int16")
        _tif(label_path(t, YEAR), label, "uint8", 255)
        _tif(label_codes_path(t, YEAR), np.stack([label + 1, label + 2]).astype(np.uint8), "uint8", 0)
    return phases


def test_sampling_uses_only_the_tiles_four_phase_composites(cfg, data):
    t = TILES[0]
    d = pq.read_table(local(sample_tile(t, YEAR, cfg))).to_pydict()
    months = set(S.phase_months(data[t]))
    assert set(d["month"]) == months and len(d["row"]) == 4 * (80 // 4) * 4   # 4 classes x 4 anchors x 20
    assert min(d["col"]) >= 4
    for m in months:
        assert sum(1 for x in d["month"] if x == m) == 80
    assert set(feature_names(cfg)) <= set(pq.read_table(local(sample_tile(t, YEAR, cfg))).column_names)


def test_sampled_features_equal_window_features(cfg, data):
    t = TILES[1]
    d = pq.read_table(local(sample_tile(t, YEAR, cfg))).to_pydict()
    names = feature_names(cfg)
    for i in (0, 57, 140, 250):
        m, r, c = int(d["month"][i]), d["row"][i], d["col"][i]
        read = lambda mm: rasterio.open(local(composite_path(t, YEAR, mm))).read()  # noqa: E731
        anchor, lags = read(m), [read(S.lag_month(m, k)) for k in OFFS]
        pad = lambda a: np.pad(a, ((0, 0), (HALO, HALO), (HALO, HALO)))  # noqa: E731
        pa_ = pad(anchor); pa_[6, :HALO] = 2; pa_[6, -HALO:] = 2; pa_[6, :, :HALO] = 2; pa_[6, :, -HALO:] = 2
        pls = []
        for x in lags:
            p = pad(x); p[6, :HALO] = 2; p[6, -HALO:] = 2; p[6, :, :HALO] = 2; p[6, :, -HALO:] = 2
            pls.append(p)
        _, win = S.compute_window(pa_, pls, m, list(cfg.features.groups), OFFS)
        want = win[HALO:-HALO, HALO:-HALO][r, c]
        got = np.array([d[n][i] for n in names], np.float32)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4, equal_nan=True)


def test_sample_table_rejects_foreign_tiles_and_never_mixes_with_single(cfg, data):
    with pytest.raises(ValueError, match="training tile"):
        sample_tile("40RCN", YEAR, cfg)
    ref = build_sample_table(TILES, YEAR, cfg)
    assert sample_key(cfg) in ref.name and sample_key(SINGLE) not in ref.name


@pytest.fixture
def run(cfg, data):
    build_sample_table(TILES, YEAR, cfg)
    cfg2 = cfg.model_copy(update={"model": cfg.model.model_copy(update={"params": {"learning_rate": 0.3, "num_leaves": 7, "min_data_in_leaf": 5}})})
    return train_model(YEAR, cfg2), cfg2


def test_training_writes_a_seasonal_manifest_with_cv(run, data):
    ref, cfg = run
    m = read_manifest(ref)
    assert m["kind"] == "seasonal" and m["lag_offsets"] == [3, 6, 9] and m["features"] == feature_names(cfg)
    assert m["phase_assignment"] == {t: list(S.phase_months(data[t])) for t in TILES}
    assert m["config_hash"] == cfg.hash() and m["phase_seed"] == 42 and m["lag_dropout"] == 0.0
    cv = (ref / "cv_metrics.json").read_json()
    assert "mean_macro_f1" in cv
    assert check_seasonal_manifest(m, cfg) == [3, 6, 9]
    with pytest.raises(ValueError, match="seasonal"):
        check_seasonal_manifest(m, SINGLE)


def _write_composite(path, img):
    with rasterio.open(path, "w", driver="GTiff", height=img.shape[1], width=img.shape[2], count=7, dtype="int16",
                       crs="EPSG:32636", transform=T) as d:
        d.write(img)


def test_predict_seasonal(run, tmp_path):
    ref, cfg = run
    names = ["T_202201.tif", "T_202110.tif", "T_202107.tif", "T_202104.tif"]
    imgs = [rand_img(30, 40, s, invalid=0.0) for s in range(4)]
    imgs[0][6, :5, :5] = 2           # anchor invalid
    imgs[1][6, 10:15, 10:15] = 2     # lag invalid: still predicted
    paths = []
    for n, img in zip(names, imgs):
        paths.append(tmp_path / n)
        _write_composite(paths[-1], img)
    anchor, lags = paths[0], paths[1:]
    out = predict_image(anchor, cfg, ref, lags=lags, workers=1, block=24, out_dir=tmp_path / "out")
    with out.read() as p, rasterio.open(p) as d:
        cls = d.read(1)
    assert (cls[:5, :5] == 255).all() and (cls[10:15, 10:15] < 4).all() and (cls[5:, 5:][~(imgs[0][6, 5:, 5:] > 1)] < 4).all()
    meta = json.loads((out.parent / "T_202201.json").read_text())
    assert meta["model_kind"] == "seasonal" and meta["lag_months"] == ["202110", "202107", "202104"]
    assert meta["lag_offsets"] == [3, 6, 9]
    # a ±1 fallback lag is accepted and recorded
    fb = tmp_path / "T_202111.tif"
    _write_composite(fb, imgs[1])
    out2 = predict_image(anchor, cfg, ref, lags=[fb, *lags[1:]], workers=1, out_dir=tmp_path / "out2")
    assert json.loads((out2.parent / "T_202201.json").read_text())["lag_months"][0] == "202111"
    # wrong lag month / missing lags / grid mismatch
    with pytest.raises(ValueError, match="expects 3"):
        predict_image(anchor, cfg, ref, lags=[lags[1], lags[1], lags[2]], out_dir=tmp_path / "x")
    with pytest.raises(ValueError, match="lag composites"):
        predict_image(anchor, cfg, ref, out_dir=tmp_path / "x")
    small = tmp_path / "T_202110_small.tif"
    _write_composite(small, rand_img(10, 10, 0))
    with pytest.raises(ValueError):
        predict_image(anchor, cfg, ref, lags=[small, *lags[1:]], out_dir=tmp_path / "x")


def test_single_image_run_refuses_lags(tmp_path):
    from landcover.backends import get_backend
    from landcover_v2.features import feature_names as single_names
    from tests.conftest import make_run
    names = single_names(list(SINGLE.features.groups))
    rng = np.random.default_rng(0)
    be = get_backend("lightgbm")
    model = be.fit(be.full_params({"num_leaves": 7}, 4, 0), rng.normal(size=(200, len(names))).astype(np.float32),
                   rng.integers(0, 4, 200), rounds=3)
    (tmp_path / "m").mkdir()
    run = make_run("single", {"kind": "single_image", "backend": "lightgbm", "model_file": model.save(tmp_path / "m"),
                              "features": names, "classes": SINGLE.classes.names, "nodata": 255},
                   {"model.txt": (tmp_path / "m" / "model.txt").read_bytes()})
    img = tmp_path / "T_202201.tif"
    _write_composite(img, rand_img(20, 20, 0))
    with pytest.raises(ValueError, match="not a seasonal"):
        predict_image(img, SINGLE, run, lags=[img], out_dir=tmp_path / "o")


# ---- lag dropout and missing lags ------------------------------------------------------------------------

def test_lag_dropout_blanks_one_lag_per_affected_sample_and_is_reproducible():
    from landcover_v2.seasonal_sample import drop_lags
    lags = [rand_img(1, 2000, s, invalid=0.0).reshape(7, 2000) for s in range(3)]
    run = lambda seed: drop_lags(lags, 0.15, np.random.default_rng(seed))  # noqa: E731
    a, b = run(1), run(1)
    assert all((x == y).all() for x, y in zip(a, b))
    assert not all((x == y).all() for x, y in zip(a, run(2)))
    blanked = np.stack([x[6] >= 2 for x in a])
    assert (blanked.sum(0) <= 1).all()                       # at most one lag per sample
    assert 0.10 < blanked.any(0).mean() < 0.20               # about the configured share
    assert blanked.any(1).all()                              # every lag gets picked sometimes
    assert (lags[0][6] == 0).all()                           # inputs untouched
    assert not any(x[6].any() for x in drop_lags(lags, 0.0, np.random.default_rng(1)))


def test_sampling_applies_dropout_reproducibly_and_only_to_lag_features(cfg, data):
    t = TILES[0]
    off = pq.read_table(local(sample_tile(t, YEAR, cfg))).to_pydict()
    on_cfg = cfg.model_copy(update={"seasonal": cfg.seasonal.model_copy(update={"lag_dropout": 0.2})})
    on = pq.read_table(local(sample_tile(t, YEAR, on_cfg))).to_pydict()
    lag_cols = [f"lag{k}_{n}" for k in OFFS for n in S.POINT_NAMES]
    anchor_cols = [c for c in feature_names(cfg) if c not in lag_cols and not c.startswith("tmp_")]
    for c in anchor_cols:
        np.testing.assert_array_equal(np.array(off[c], float), np.array(on[c], float))
    nan_lags = np.stack([np.isnan(np.array(on[f"lag{k}_ndvi"], float)) for k in OFFS])
    assert (nan_lags.sum(0) <= 1).all() and 0.05 < nan_lags.any(0).mean() < 0.4
    assert not any(np.isnan(np.array(off[c], float)).any() for c in lag_cols)


def test_a_fully_invalid_lag_still_gives_a_full_map(run, tmp_path):
    ref, cfg = run
    names = ["T_202201.tif", "T_202110.tif", "T_202107.tif", "T_202104.tif"]
    imgs = [rand_img(30, 40, s, invalid=0.0) for s in range(4)]
    imgs[0][6, :4, :4] = 2           # anchor-invalid corner stays nodata
    imgs[2][6] = 2                   # the whole of one lag is invalid
    paths = []
    for n, img in zip(names, imgs):
        paths.append(tmp_path / n)
        _write_composite(paths[-1], img)
    out = predict_image(paths[0], cfg, ref, lags=paths[1:], workers=1, out_dir=tmp_path / "out")
    with out.read() as p, rasterio.open(p) as d:
        cls = d.read(1)
    assert (cls[:4, :4] == 255).all()
    cls[:4, :4] = 0
    assert (cls < 4).all()


# ---- evaluation: per-month CV, acceptance, holdout ---------------------------------------------------------

def test_month_metrics_split_by_anchor_month():
    from landcover_v2.seasonal_eval import month_metrics
    y = np.array([0, 1, 1, 0, 1, 1]); pred = np.array([0, 1, 0, 0, 1, 1]); months = np.array([1, 1, 1, 4, 4, 4])
    out = month_metrics(y, pred, months, 2)
    assert set(out) == {"1", "4"} and out["1"]["n"] == 3 and out["4"]["accuracy"] == 1.0
    assert out["1"]["recall"][1] == 0.5


def _cv(prec, rec, f1):
    return {"mean_macro_f1": f1, "folds": {"a": {"precision": [0.9, prec], "recall": [0.9, rec]},
                                           "b": {"precision": [0.9, prec + 0.02], "recall": [0.9, rec + 0.02]}}}


def test_acceptance_pass_and_fail_against_thresholds():
    from landcover_v2.seasonal_eval import acceptance
    base = _cv(0.70, 0.80, 0.86)
    ok = acceptance(base, _cv(0.76, 0.79, 0.87), 1)
    assert ok["pass"] and ok["agri_precision"]["delta"] == 0.06 and ok["agri_recall"]["delta"] == -0.01
    assert not acceptance(base, _cv(0.74, 0.80, 0.87), 1)["agri_precision"]["pass"]       # +0.04 < +0.05
    assert not acceptance(base, _cv(0.80, 0.77, 0.87), 1)["agri_recall"]["pass"]          # -0.03 < -0.02
    bad_f1 = acceptance(base, _cv(0.80, 0.80, 0.85), 1)
    assert not bad_f1["macro_f1"]["pass"] and not bad_f1["pass"]
    assert acceptance(base, _cv(0.80, 0.80, 0.86), 1)["macro_f1"]["pass"]                  # no drop is fine


def test_cv_reports_metrics_per_anchor_month_and_comparison_has_acceptance(run, data):
    ref, cfg = run
    by_month = (ref / "cv_metrics.json").read_json()["by_month"]
    assert set(by_month) == {str(m) for p in set(data.values()) for m in S.phase_months(p)}
    assert sum(v["n"] for v in by_month.values()) == read_manifest(ref)["n_samples"]
    ref2 = train_model(YEAR, cfg, baseline=ref)
    acc = (ref2 / "comparison.json").read_json()["acceptance"]
    assert set(acc) == {"agri_precision", "agri_recall", "macro_f1", "pass"} and acc["macro_f1"]["delta"] == 0


def test_lag_check_wraps_within_a_year_only_when_asked(tmp_path):
    a, lags = Path("T_202101.tif"), [Path("T_202110.tif"), Path("T_202107.tif"), Path("T_202104.tif")]
    with pytest.raises(ValueError):
        S.check_lag_months(a, lags, 1, OFFS)
    assert S.check_lag_months(a, lags, 1, OFFS, wrap=True) == ["202110", "202107", "202104"]


def test_holdout_scores_every_month_per_tile_and_refuses_training_tiles(run, data):
    from landcover_v2.seasonal_eval import agri_class, score_holdout, write_holdout_report
    ref, cfg = run
    hold = "40RCN"
    label = np.full((H, W), 255, np.uint8)
    label[:9], label[9:18], label[18:27], label[27:] = 0, 1, 2, 3
    _tif(label_path(hold, YEAR), label, "uint8", 255)
    for m in range(1, 13):
        img = rand_img(H, W, 100 + m, invalid=0.0)
        _tif(composite_path(hold, YEAR, m), img, "int16")
    res = score_holdout([hold], YEAR, cfg, ref)
    months = res["tiles"][hold]["months"]
    assert list(months) == [str(m) for m in range(1, 13)] and all(v["n"] > 0 for v in months.values())
    assert res["summary"]["mean_macro_f1"] is not None
    md = write_holdout_report(res, ref, agri_class(cfg))
    assert md.exists() and (ref / "evaluation" / "holdout_seasonal.json").exists()
    with pytest.raises(ValueError, match="never trained"):
        score_holdout([TILES[0]], YEAR, cfg, ref)
    subset = score_holdout([hold], YEAR, cfg, ref, months=[1, 7])
    assert list(subset["tiles"][hold]["months"]) == ["1", "7"]
    assert subset["tiles"][hold]["months"]["7"]["macro_f1"] == months["7"]["macro_f1"]  # lags still come from the full year


# ---- stage 2 (refined maps) on a seasonal parent ---------------------------------------------------------------

def _stage2_for(parent_ref, parent_hash, tmp_path):
    from landcover.backends import get_backend
    from landcover_v2.features import feature_names as fnames
    from tests.conftest import make_run
    g2 = ["single_bands", "single_fine", "single_month"]
    names = fnames(g2)
    rng = np.random.default_rng(0)
    be = get_backend("lightgbm")
    d = tmp_path / "m2"
    d.mkdir(exist_ok=True)
    f = be.fit(be.full_params({"num_leaves": 7}, 2, 0), rng.uniform(200, 3000, (300, len(names))).astype(np.float32),
               rng.integers(0, 2, 300), rounds=20).save(d)
    manifest = {"kind": "builtup_stage2", "backend": "lightgbm", "model_file": f, "features": names,
                "feature_groups": g2, "parent_run": parent_ref.name, "parent_config_hash": parent_hash,
                "output_codes": {"building": 4, "other_human_made": 5}, "overture_release": "r1"}
    return make_run(f"stage2_{parent_ref.name}", manifest, {f: (d / f).read_bytes()})


def _anchor_and_lags(tmp_path):
    names = ["T_202201.tif", "T_202110.tif", "T_202107.tif", "T_202104.tif"]
    paths = []
    for i, n in enumerate(names):
        paths.append(tmp_path / n)
        _write_composite(paths[-1], rand_img(30, 40, i, invalid=0.0))
    return paths[0], paths[1:]


def test_refined_prediction_from_a_seasonal_run(run, tmp_path):
    from landcover_v2.builtup_config import load_builtup_config
    from landcover_v2.refine import refine_image
    ref, cfg = run
    bcfg = load_builtup_config(CONF / "builtup.yaml")
    s2 = _stage2_for(ref, read_manifest(ref)["config_hash"], tmp_path)
    anchor, lags = _anchor_and_lags(tmp_path)
    out = refine_image(anchor, cfg, bcfg, ref, s2, lags=lags, workers=1, block=24, out_dir=tmp_path / "out")
    hm = {v: k for k, v in cfg.classes.names.items()}["human_made"]
    stage1 = predict_image(anchor, cfg, ref, lags=lags, workers=1, out_dir=tmp_path / "s1")
    with out.read() as p, rasterio.open(p) as d:
        refined = d.read(1)
    with stage1.read() as p, rasterio.open(p) as d:
        base = d.read(1)
    np.testing.assert_array_equal(refined[base != hm], base[base != hm])
    assert set(np.unique(refined[base == hm])) <= {hm, 4, 5}
    assert out.sibling(out.name.replace("_refined_class", "_building_proba")).exists()
    meta = out.sibling(out.name.replace("_class.tif", ".json")).read_json()
    assert meta["kind"] == "refined_prediction" and meta["model_kind"] == "seasonal"
    assert meta["lag_months"] == ["202110", "202107", "202104"] and meta["lag_offsets"] == [3, 6, 9]
    assert meta["stage1_run"] == ref.name and meta["stage2_run"] == s2.name and meta["builtup_codes"] == [hm, 4, 5]


def test_refine_needs_lags_for_a_seasonal_run_and_refuses_a_foreign_stage2(run, tmp_path):
    from landcover_v2.builtup_config import load_builtup_config
    from landcover_v2.refine import refine_image
    from tests.conftest import make_run
    ref, cfg = run
    bcfg = load_builtup_config(CONF / "builtup.yaml")
    anchor, lags = _anchor_and_lags(tmp_path)
    s2 = _stage2_for(ref, read_manifest(ref)["config_hash"], tmp_path)
    with pytest.raises(ValueError, match="lag composites"):
        refine_image(anchor, cfg, bcfg, ref, s2, workers=1, out_dir=tmp_path / "x")
    # stage 2 trained on a different parent (here a single-image run) is still refused, before any prediction
    single = make_run("single_parent", {"kind": "single_image", "config_hash": "abc"})
    foreign = _stage2_for(single, "abc", tmp_path)
    with pytest.raises(ValueError, match="parent run"):
        refine_image(anchor, cfg, bcfg, ref, foreign, lags=lags, workers=1, out_dir=tmp_path / "x")
    stale = _stage2_for(ref, "not-the-hash", tmp_path)
    with pytest.raises(ValueError, match="config hash"):
        refine_image(anchor, cfg, bcfg, ref, stale, lags=lags, workers=1, out_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_cli_allows_lags_with_refine_run():
    from landcover_v2.cli import build_parser
    a = build_parser().parse_args(["predict", "-c", "x.yaml", "--run", "r", "-i", "a.tif", "--lags", "l1.tif", "l2.tif",
                                   "l3.tif", "--refine-run", "s2"])
    assert a.refine_run == "s2" and len(a.lags) == 3
