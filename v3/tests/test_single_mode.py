"""sample -> train -> predict for the single mode on a small fixture tile (labels and composites written directly)."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin

from landcover_v3 import cli, predict, sample, train
from landcover_v3.composite_io import BAND_NAMES, WATER_BAND_NAMES
from landcover_v3.config import load_config
from landcover_v3.labels import PARTIAL, UNLABELLED
from landcover_v3.paths import (composite_path, composite_water_path, label_meta_path, label_path,
                                prediction_path)
from tests.conftest import local

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
N, X0, Y0 = 60, 357000.0, 3430000.0
FP = "f" * 16
TRANSFORM = from_origin(X0, Y0, 10, 10)
# per class: (B04, B08, B11) so a model can separate them
SPECTRA = {0: (200, 100, 50), 1: (400, 3000, 1500), 2: (2500, 2600, 3000), 4: (1800, 1900, 2200)}


def static_labels():
    lab = np.full((N, N), UNLABELLED, np.uint8)
    lab[0:20, 10:] = 1
    lab[20, 10:] = PARTIAL
    lab[21:40, 10:] = 2
    lab[40:, 10:] = 4
    lab[:, 30:34] = UNLABELLED          # an unlabelled stripe
    return lab


def class_image(month_lab):
    img = np.zeros((7, N, N), np.int16)
    for c, (r, nir, sw) in SPECTRA.items():
        m = month_lab == c
        img[2][m], img[3][m], img[4][m] = r, nir, sw
    img[0], img[1] = 300, 400
    return img


@pytest.fixture
def cfg(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text())
    raw["tiles"] = {"train": ["36RUV"], "holdout": ["40RCN"], "gaza": []}
    raw["window"] = {"start": "2026-01", "end": "2026-02"}
    raw["labels"]["min_class_pixels"] = 100
    raw["sampling"] = {"seed": 7, "per_class_per_tile": 120}
    raw["model"] = {"num_rounds": 20}
    path = tmp_path / "v3.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_config(path)
    write_tile(cfg)
    return cfg


def write_tile(cfg, tile="36RUV", fp=FP):
    lab = static_labels()
    osm_water = np.zeros((N, N), np.uint8)
    osm_water[:, :10] = 100
    prof = dict(driver="GTiff", height=N, width=N, crs="EPSG:32636", transform=TRANSFORM)
    with label_path(tile).write() as p, rasterio.open(p, "w", count=6, dtype="uint8", **prof) as d:
        d.write(lab, 1)
        d.write(osm_water, 5)
    label_meta_path(tile).write_json({"tile": tile, "fingerprint": fp})
    month_lab = lab.copy()
    month_lab[:, :10] = 0
    for y, m in cfg.window.months():
        img = class_image(month_lab)
        if m == 2:
            img[6, 0:5, 20:30] = 2          # anchor missing here in month 2
        with composite_path(tile, y, m).write() as p, rasterio.open(
                p, "w", count=7, dtype="int16", **prof) as d:
            d.write(img)
            for i, n in enumerate(BAND_NAMES, 1):
                d.set_band_description(i, n)
        share = np.where(osm_water > 0, 1.0, 0.0).astype(np.float32)
        with composite_water_path(tile, y, m).write() as p, rasterio.open(
                p, "w", count=2, dtype="float32", **prof) as d:
            d.write(share, 1)
            d.write(np.full((N, N), 5, np.float32), 2)


def rows(folder):
    with (folder / sample.ROWS_FILE).read() as p:
        return pq.read_table(p).to_pydict()


def test_sample_is_deterministic_for_a_seed_and_records_the_label_fingerprint(cfg):
    a = sample.build_samples(cfg)
    first = rows(a)
    again = sample.build_samples(cfg, force=True)
    assert rows(again) == first
    manifest = (a / "manifest.json").read_json()
    assert manifest["label_fingerprint"] == FP and manifest["seed"] == 7
    other = cfg.model_copy(update={"sampling": cfg.sampling.model_copy(update={"seed": 8})})
    assert sample.build_samples(other).name != a.name and rows(sample.build_samples(other)) != first


def test_sample_is_balanced_fresh_per_month_and_clean(cfg):
    r = rows(sample.build_samples(cfg))
    label, month = np.array(r["label"]), np.array(r["month"])
    for c in (0, 1, 2, 4):
        assert (label == c).sum() == 120 and ((label == c) & (month == 1)).sum() == 60
    assert not set(label) & {3, PARTIAL, UNLABELLED}                   # class 3 has no pixels; no boundary / unlabelled
    px = list(zip(r["row"], r["col"]))
    assert len(set(px)) == len(px)                                     # fresh pixels per month, none repeated
    assert not any(0 <= row < 5 and 20 <= col < 30 and m == 2 for row, col, m in zip(r["row"], r["col"], r["month"]))
    assert not any(col >= 10 and (row == 20 or 30 <= col < 34) for row, col in px)   # partial row, unlabelled stripe


def test_a_class_below_min_pixels_gives_no_samples_and_sparse_months_give_all(cfg):
    big = cfg.model_copy(update={"labels": cfg.labels.model_copy(update={"min_class_pixels": 900})})
    assert set(rows(sample.build_samples(big))["label"]) == {1, 4}      # water (600) and building (874) are too small
    few = cfg.model_copy(update={"sampling": cfg.sampling.model_copy(update={"per_class_per_tile": 4000})})
    r = rows(sample.build_samples(few))
    assert np.sum(np.array(r["label"]) == 1) < 4000                    # contributes all it has


def test_sample_features_match_the_single_feature_set(cfg):
    folder = sample.build_samples(cfg)
    with (folder / "single.parquet").read() as p:
        t = pq.read_table(p)
    from landcover_v3.features import feature_names
    assert t.column_names == feature_names("single") and t.num_rows == (folder / "manifest.json").read_json()["n_rows"]


def test_train_manifest_and_reproducibility(cfg):
    key = sample.build_samples(cfg).name
    run = train.train_model(cfg, key, "single")
    m = (run / "manifest.json").read_json()
    assert m["samples"]["key"] == key and m["labels"]["fingerprint"] == FP and m["seed"] == 7
    assert m["mode"] == "single" and len(m["features"]) > 30 and m["params"]["objective"] == "multiclass"
    assert (run / "model.txt").exists()
    second = train.train_model(cfg, key, "single")
    with (run / "model.txt").read() as a, (second / "model.txt").read() as b:
        assert a.read_text().split("pandas_categorical")[0] == b.read_text().split("pandas_categorical")[0]


def test_predict_writes_a_five_class_map_with_nodata_where_the_anchor_is_missing(cfg):
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    out = predict.predict_tile_month(run, "36RUV", 2026, 2)
    assert out == prediction_path(run.name, "36RUV", 2026, 2)
    with rasterio.open(local(out)) as ds:
        pred = ds.read(1)
        assert ds.dtypes[0] == "uint8" and ds.nodata == 255 and ds.shape == (N, N)
    assert (pred[0:5, 20:30] == 255).all() and (pred[10:, :] != 255).all()
    assert set(np.unique(pred)) <= {0, 1, 2, 3, 4, 255}
    truth = static_labels()
    ok = (truth[:, 10:] == pred[:, 10:]) & np.isin(truth[:, 10:], [1, 2, 4])
    assert ok.sum() / np.isin(truth[:, 10:], [1, 2, 4]).sum() > 0.9
    assert (pred[:, :10] == 0).mean() > 0.9


def test_cli_sample_train_predict(cfg, tmp_path, capsys):
    cpath = tmp_path / "v3.yaml"
    assert cli.main(["sample", "-c", str(cpath)]) == 0
    assert "sample set" in capsys.readouterr().out
    assert cli.main(["train", "--mode", "single", "-c", str(cpath)]) == 0
    run = capsys.readouterr().out.split("run ")[-1].strip()
    assert cli.main(["predict", "--mode", "single", "--run", run, "--tile", "36RUV", "--month", "2026-01",
                     "-c", str(cpath)]) == 0
    assert prediction_path(run, "36RUV", 2026, 1).exists()


def test_holdout_tiles_are_refused(cfg):
    with pytest.raises(ValueError, match="only training tiles"):
        sample.build_samples(cfg, ["40RCN"])


def test_draw_month_takes_all_it_has_when_short(cfg):
    import numpy as np
    from landcover_v3.sample import draw_month
    label = np.zeros((4, 4), np.uint8)
    label[0, :2] = 1
    taken = np.zeros(16, bool)
    rng = np.random.default_rng(0)
    first = draw_month(label, np.ones((4, 4), bool), taken, [1], {1: 5}, rng)
    assert len(first[0][1]) == 2 and taken.sum() == 2


def test_tile_folds_never_split_a_tile_across_train_and_validation():
    tiles = np.array(["A"] * 5 + ["B"] * 4 + ["C"] * 3 + ["D"] * 2 + ["E"] * 6)
    folds = train.tile_folds(tiles, 3, seed=1)
    assert len(folds) == 3
    seen = []
    for tr, va in folds:
        assert not set(tiles[tr]) & set(tiles[va])
        assert len(tr) + len(va) == len(tiles)
        seen += list(va)
    assert sorted(seen) == list(range(len(tiles)))            # each row validated exactly once
    with pytest.raises(ValueError, match="at least 2"):
        train.tile_folds(np.array(["A", "A"]), 3, seed=1)


def test_prior_correction_on_synthetic_probabilities():
    natural = {"water": 10, "building": 10, "other_human_made": 0, "agricultural": 60, "other": 20}
    sampled = {"water": 25, "building": 25, "other_human_made": 0, "agricultural": 25, "other": 25}
    by_name = lambda d: {train.CLASS_NAMES[c]: v for c, v in zip(range(5), d.values())}
    w = train.class_prior_weights(by_name(natural), by_name(sampled))
    assert np.allclose(w, [0.4, 0.4, 0.0, 2.4, 0.8]) and w[2] == 0     # natural / sampled share; absent class 0
    proba = np.full((2, 5), 0.2)
    out = train.correct_priors(proba, [0.1, 0.1, 0.0, 0.6, 0.2])
    assert np.allclose(out.sum(1), 1) and np.allclose(out[0], [0.1, 0.1, 0.0, 0.6, 0.2])
    flat = train.correct_priors(proba, [1, 1, 1, 1, 1])
    assert np.allclose(flat, proba)                           # neutral weights change nothing
    close = np.array([[0.30, 0.10, 0.0, 0.35, 0.25]])         # argmax moves to the frequent class
    assert train.correct_priors(close, [0.1, 0.1, 0.0, 0.6, 0.2]).argmax() == 3


def test_defaults_leave_training_unchanged_and_record_no_tuning_or_prior(cfg):
    run = train.train_model(cfg, sample.build_samples(cfg).name, "single")
    m = (run / "manifest.json").read_json()
    assert m["tuning"] is None and m["prior_correction"] is None


def test_tuning_and_prior_correction_are_recorded_and_applied(cfg):
    tuned = cfg.model_copy(update={"model": cfg.model.model_copy(
        update={"n_trials": 2, "cv_folds": 2, "prior_correction": True})})
    two = tuned.model_copy(update={"tiles": tuned.tiles.model_copy(update={"train": ["36RUV", "36SXA"]})})
    write_tile(two, "36SXA")
    key = sample.build_samples(two).name
    run = train.train_model(two, key, "single")
    m = (run / "manifest.json").read_json()
    assert m["tuning"]["n_trials"] == 2 and m["tuning"]["folds"] == 2 and "learning_rate" in m["params"]
    assert len(m["prior_correction"]["weights"]) == 5
    out = predict.predict_tile_month(run, "36RUV", 2026, 1)
    assert out.exists()


def test_parallel_sampling_gives_the_same_set_as_sequential(cfg):
    write_tile(cfg, "36RVV")
    two = cfg.model_copy(update={"tiles": cfg.tiles.model_copy(update={"train": ["36RUV", "36RVV"]})})
    seq = rows(sample.build_samples(two))
    par = rows(sample.build_samples(two, force=True, workers=2))
    assert par == seq and set(par["tile"]) == {"36RUV", "36RVV"}
