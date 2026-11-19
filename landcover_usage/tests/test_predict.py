import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from landcover import predict as P
from landcover.config import load_config
from landcover.features import compute_features, feature_names
from landcover.backends import get_backend
from landcover.paths import composite_path

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
TILE, YEAR, H = "36RUV", 2021, 50
GROUPS = list(CFG.features.groups)


def _write(m, stack):
    p = composite_path(TILE, YEAR, m)
    p.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(p, "w", driver="GTiff", dtype="int16", count=7, height=H, width=H,
                       crs="EPSG:32636", transform=from_origin(500000, 3500000, 10, 10)) as d:
        d.write(stack)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    rng = np.random.default_rng(1)
    stacks = rng.integers(100, 3000, (12, 7, H, H)).astype(np.int16)
    stacks[:, 6] = 0
    stacks[:, 6, :, :5] = 2  # left strip: nothing valid
    for m in range(12):
        _write(m + 1, stacks[m])
    names, X = compute_features(stacks, GROUPS)
    y = (X[..., names.index("ndvi_median")] > 0).astype(int).ravel() * 3
    flat = X.reshape(H * H, -1)
    ok = ~np.isnan(flat).any(1)
    be = get_backend("lightgbm")
    params = be.full_params({"num_leaves": 7}, 4, 0)
    # train on 4 classes (label by ndvi/band quantiles) so num_class matches the config
    lab = np.digitize(flat[:, names.index("B08_median")], np.quantile(flat[ok, names.index("B08_median")], [.25, .5, .75]))
    model = be.fit(params, flat[ok], lab[ok], rounds=5)
    run = tmp_path / "run"
    run.mkdir()
    model.save(run)
    (run / "manifest.json").write_text(json.dumps({
        "backend": "lightgbm", "model_file": "model.txt", "features": feature_names(GROUPS),
        "classes": {str(k): v for k, v in CFG.classes.names.items()}}))
    return run, stacks, model, flat, ok


def test_predict_tile_matches_direct_and_nodata(setup):
    run, stacks, model, flat, ok = setup
    out = P.predict_tile(TILE, YEAR, CFG, run, workers=2, block=32)
    with rasterio.open(out) as d:
        arr = d.read(1)
        assert d.nodata == 255 and d.colormap(1)[0][:3] == (31, 120, 180)
        assert d.driver == "GTiff" and d.crs.to_epsg() == 32636
    assert arr.shape == (H, H)
    assert (arr[:, :5] == 255).all()  # zero valid months -> nodata
    expect = model.predict_proba(flat[ok]).argmax(1)
    assert (arr.ravel()[ok] == expect).all()
    assert P.predict_tile(TILE, YEAR, CFG, run) == out  # rerun is a no-op


def test_feature_mismatch_aborts_before_processing(setup):
    run, *_ = setup
    man = json.loads((run / "manifest.json").read_text())
    man["features"] = man["features"][::-1]
    (run / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="do not match"):
        P.predict_tile(TILE, YEAR, CFG, run)
    assert not (run / "predictions").exists()


def test_missing_composites(setup, tmp_path):
    run, *_ = setup
    composite_path(TILE, YEAR, 5).unlink()
    with pytest.raises(FileNotFoundError, match="composites"):
        P.predict_tile(TILE, YEAR, CFG, run)


def test_probability_cog_and_confidence(setup):
    run, stacks, model, flat, ok = setup
    out = P.predict_tile(TILE, YEAR, CFG, run, workers=2, block=32, confidence="margin")
    from landcover.paths import confidence_path, probability_path
    with rasterio.open(probability_path(run, TILE, YEAR)) as d:
        prob = d.read()
        assert d.count == 4 and set(d.dtypes) == {"uint8"}
    with rasterio.open(out) as d:
        cls = d.read(1)
    sums = prob[:, cls != 255].astype(int).sum(0)
    assert np.abs(sums - 100).max() <= 2
    assert (prob[:, :, :5] == 255).all()
    with rasterio.open(confidence_path(run, TILE, YEAR)) as d:
        conf = d.read(1)
    assert (conf[:, :5] == 255).all() and (conf[cls != 255] <= 100).all()
    srt = np.sort(prob[:, cls != 255].astype(int), axis=0)
    assert (conf[cls != 255] == srt[-1] - srt[-2]).all()


def test_no_confidence_by_default(setup):
    run, *_ = setup
    from landcover.paths import confidence_path
    P.predict_tile(TILE, YEAR, CFG, run, workers=2, block=32)
    assert not confidence_path(run, TILE, YEAR).exists()


def test_resume_skips_finished_blocks(setup, monkeypatch):
    run, stacks, model, flat, ok = setup
    real = P._work
    calls = []

    def flaky(win):
        if len(calls) >= 2:
            raise RuntimeError("killed")
        calls.append(win)
        return real(win)

    # run in-process (workers can't be monkeypatched): emulate the pool with a sequential executor
    class Seq:
        def __init__(self, n, initializer, initargs): initializer(*initargs)
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def map(self, fn, it): return map(fn, it)

    monkeypatch.setattr(P, "ProcessPoolExecutor", Seq)
    monkeypatch.setattr(P, "_work", flaky)
    with pytest.raises(RuntimeError):
        P.predict_tile(TILE, YEAR, CFG, run, block=32)
    blocks = list((run / "predictions" / ".blocks" / f"{TILE}_{YEAR}_b32").glob("*.npz"))
    assert len(blocks) == 2
    monkeypatch.setattr(P, "_work", lambda win: (calls.append(win), real(win))[1])
    calls.clear()
    out = P.predict_tile(TILE, YEAR, CFG, run, block=32)
    assert len(calls) == 4 - 2  # 50px tile / 32px blocks = 4 blocks, 2 already done
    with rasterio.open(out) as d:
        arr = d.read(1)
    assert (arr.ravel()[ok] == model.predict_proba(flat[ok]).argmax(1)).all()
    assert not (run / "predictions" / ".blocks" / f"{TILE}_{YEAR}_b32").exists()


def test_window_months_rolling_calendar_order():
    from landcover.predict import window_months
    assert window_months(2021, None) == [(2021, m) for m in range(1, 13)]
    w = window_months(2021, 3)
    assert [m for _, m in w] == list(range(1, 13))  # calendar order kept
    assert w[:3] == [(2021, 1), (2021, 2), (2021, 3)] and w[3:] == [(2020, m) for m in range(4, 13)]
    assert window_months(2021, 12) == window_months(2021, None)
    with pytest.raises(ValueError):
        window_months(2021, 0)


def test_monthly_prediction_paths_do_not_clash_with_annual():
    from landcover.paths import prediction_path
    assert prediction_path(Path("r"), "T", 2021).name == "T_2021_class.tif"
    assert prediction_path(Path("r"), "T", 2021, 3).name == "T_202103_class.tif"
