"""compare-v2: v2 class-map files (read from a folder, no v2 code) vs the v3 run, scored on collapsed classes."""
import numpy as np
import rasterio
import pytest

from landcover_v3 import compare_v2, sample, train
from landcover_v3.paths import composite_path
from landcover_v3.water import monthly_labels
from tests.test_single_mode import TRANSFORM, cfg, write_tile  # noqa: F401  (cfg is a fixture)

COLLAPSED = ["water", "agricultural", "human_made", "other"]
# v2 codes: 0 water, 1 agricultural, 2 human_made, 3 other, 4 building, 5 other_human_made, 255 nodata
V2_OF_V3 = {0: 0, 1: 1, 2: 4, 3: 5, 4: 3}


def write_v2_map(folder, tile, year, month, arr, name=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name or f"{tile}_{year}{month:02d}_class.tif")
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                       crs="EPSG:32636", transform=TRANSFORM, nodata=255) as d:
        d.write(arr.astype(np.uint8), 1)


def v2_from_labels(cfg, tile, y, m, edit=None):  # noqa: F811
    lab = monthly_labels(cfg, tile, y, m)
    out = np.full(lab.shape, 255, np.uint8)
    for v3, v2 in V2_OF_V3.items():
        out[lab == v3] = v2
    return edit(out, lab) if edit else out


@pytest.fixture
def run(cfg):  # noqa: F811
    write_tile(cfg, "40RCN")
    return train.train_model(cfg, sample.build_samples(cfg).name, "single")


def test_perfect_v2_maps_score_one_on_collapsed_classes_side_by_side_with_v3(cfg, run, tmp_path):  # noqa: F811
    maps = tmp_path / "v2maps"
    for y, m in cfg.window.months():
        write_v2_map(maps, "40RCN", y, m, v2_from_labels(cfg, "40RCN", y, m))
    rep = compare_v2.compare_v2(cfg, run, maps)
    assert rep["classes"] == COLLAPSED
    v2 = rep["overall"]["v2"]["classes"]
    assert v2["human_made"]["f1"] == 1.0 and v2["agricultural"]["precision"] == 1.0
    assert rep["overall"]["v3"]["classes"]["human_made"]["status"] == "ok"
    assert rep["tiles"]["40RCN"]["missing_months"] == []


def test_every_built_up_v2_code_counts_as_human_made_and_v2_errors_lower_only_v2(cfg, run, tmp_path):  # noqa: F811
    maps = tmp_path / "v2maps"

    def edit(out, lab):
        out[lab == 2] = np.resize(np.array([2, 4, 5], np.uint8), (int((lab == 2).sum()),))   # undetermined/building/other
        out[:, 40:44] = 255                                                                   # v2 nodata
        out[0:10, 12:50] = 0                                                                  # agricultural called water
        return out

    for y, m in cfg.window.months():
        write_v2_map(maps, "40RCN", y, m, v2_from_labels(cfg, "40RCN", y, m, edit))
    rep = compare_v2.compare_v2(cfg, run, maps)
    v2, v3 = rep["overall"]["v2"], rep["overall"]["v3"]
    assert v2["classes"]["human_made"]["f1"] == 1.0           # codes 2, 4 and 5 are all human_made
    assert v2["classes"]["agricultural"]["recall"] < 1.0 and v2["classes"]["water"]["precision"] < 1.0
    assert v3["classes"]["agricultural"]["recall"] > 0.99      # same pixels, v3 unaffected by v2's mistakes
    assert v2["scored_px"] == v3["scored_px"]                  # identical pixel set; v2 nodata columns left out
    assert np.array(v2["confusion"]["matrix"]).sum() == v2["scored_px"]


def test_a_month_without_a_v2_map_is_reported_missing_and_scored_for_neither(cfg, run, tmp_path):  # noqa: F811
    maps = tmp_path / "v2maps"
    write_v2_map(maps / "sub", "40RCN", 2026, 1, v2_from_labels(cfg, "40RCN", 2026, 1),
                 name="40RCN_202601_refined_class.tif")        # found by name, in a subfolder
    rep = compare_v2.compare_v2(cfg, run, maps)
    t = rep["tiles"]["40RCN"]
    assert t["months"] == ["2026-01"] and t["missing_months"] == ["2026-02"]
    assert "v3" in compare_v2.render_markdown(rep) and "Missing v2 maps" in compare_v2.render_markdown(rep)


def test_bad_input_is_refused(cfg, run, tmp_path):  # noqa: F811
    with pytest.raises(FileNotFoundError):
        compare_v2.compare_v2(cfg, run, tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        compare_v2.compare_v2(cfg, run, tmp_path / "empty")
    with pytest.raises(ValueError, match="holdout"):
        compare_v2.compare_v2(cfg, run, tmp_path, tiles=["36RUV"])
    write_v2_map(tmp_path / "wrong", "40RCN", 2026, 1, np.zeros((5, 5), np.uint8))
    with pytest.raises(ValueError, match="shape"):
        compare_v2.compare_v2(cfg, run, tmp_path / "wrong")
