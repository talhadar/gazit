import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import landcover.labels as labels
from landcover.cli import main
from landcover.worldcover_compare import compare_arrays, load_meta, run, to_markdown

ND = 255
# map straddles lon 33 (the boundary of cells E030 and E033) at lat ~31: 4 columns on each side
TF = from_origin(32.9996, 31.0004, 0.0001, 0.0001)
KW = dict(driver="GTiff", crs="EPSG:4326", dtype="uint8", count=1)


def _write(path, arr, transform=TF, nodata=None):
    with rasterio.open(path, "w", height=arr.shape[0], width=arr.shape[1], transform=transform, nodata=nodata, **KW) as d:
        d.write(arr, 1)


@pytest.fixture
def wc_cells(tmp_path, monkeypatch):
    """Two 3° WorldCover cells as coarse local rasters (0.001° pixels, so nearest-neighbour resampling matters)."""
    for cell, lon0 in (("N30E030", 30.0), ("N30E033", 33.0)):
        arr = np.full((3000, 3000), 40, np.uint8)  # cropland everywhere...
        if cell == "N30E030":
            arr[:, :] = 20                          # ...except shrub in the west cell
        _write(tmp_path / f"wc_{cell}.tif", arr, from_origin(lon0, 33.0, 0.001, 0.001))
    monkeypatch.setattr(labels, "WORLDCOVER_URL", str(tmp_path / "wc_{cell}.tif"))


def _map(tmp_path, name="m", classes=None, builtup=None, extra=None):
    arr = np.full((8, 8), 1, np.uint8)  # all agricultural
    arr[0, 0] = ND
    _write(tmp_path / f"{name}_class.tif", arr, nodata=ND)
    meta = {"classes": classes or {"0": "water", "1": "agricultural", "2": "human_made", "3": "other"},
            "nodata": ND, **({"builtup_codes": builtup} if builtup else {}), **(extra or {})}
    (tmp_path / f"{name}.json").write_text(json.dumps(meta))
    return tmp_path / f"{name}_class.tif"


def test_headline_numbers_from_arrays():
    from landcover.worldcover_compare import ClassMeta
    meta = ClassMeta({0: "water", 1: "agricultural", 2: "human_made", 3: "other"}, ND, (2,))
    wc = np.array([[20, 20, 20, 20], [30, 30, 60, 50], [40, 10, 0, 80], [20, 20, 20, 20]], np.uint8)
    pred = np.array([[1, 1, 3, ND], [1, 3, 1, 2], [1, 3, 3, 0], [3, 3, 3, 3]], np.uint8)
    r = compare_arrays(pred, wc, meta)
    # shrub: 3 valid pixels in row 0 (one nodata) + 4 in row 3 -> 2 agricultural of 7
    assert r["headline"]["shrub_to_agricultural"] == pytest.approx(2 / 7)
    assert r["headline"]["grass_to_agricultural"] == pytest.approx(0.5)
    assert r["headline"]["bare_to_agricultural"] == 1.0
    assert r["headline"]["built_to_agricultural"] == 0.0
    ref = r["agricultural_reference"]  # cropland + tree: (1, 3) -> 1 of 2 agricultural
    assert ref["pixels"] == 2 and ref["shares"]["agricultural"] == 0.5
    assert r["by_worldcover"]["50 built"]["shares"]["human_made"] == 1.0
    assert r["valid_pixels"] == 14  # 16 - 1 nodata - 1 WorldCover nodata


def test_codes_read_from_sidecar_and_refined_builtup(tmp_path):
    m = _map(tmp_path, classes={"0": "water", "1": "agricultural", "2": "human_made", "3": "other",
                                "4": "building", "5": "other_human_made"}, builtup=[2, 4, 5])
    meta = load_meta(m)
    assert meta.builtup_codes == (2, 4, 5) and meta.names[4] == "building"
    # without builtup_codes the built-up names are derived from the class names
    m2 = _map(tmp_path, "n", classes={"0": "water", "1": "agricultural", "2": "human_made", "3": "other",
                                      "4": "building", "5": "other_human_made"})
    assert load_meta(m2).builtup_codes == (2, 4, 5)


def test_missing_sidecar_falls_back_to_defaults(tmp_path):
    arr = np.zeros((2, 2), np.uint8)
    _write(tmp_path / "x_class.tif", arr)
    assert load_meta(tmp_path / "x_class.tif").names[1] == "agricultural"
    with pytest.raises(FileNotFoundError):
        load_meta(tmp_path / "x_class.tif", tmp_path / "nope.json")


def test_sidecar_without_classes_falls_back_to_defaults(tmp_path):
    _write(tmp_path / "x_class.tif", np.zeros((2, 2), np.uint8))
    (tmp_path / "x.json").write_text('{"model_kind": "seasonal"}')
    assert load_meta(tmp_path / "x_class.tif").names[1] == "agricultural"


def test_run_reads_two_cells_and_writes_reports(tmp_path, wc_cells):
    m = _map(tmp_path)
    out = tmp_path / "out"
    rep = run(str(m), None, out)
    c = rep["candidate"]
    # 63 valid pixels: columns 0-3 are west of lon 33 (shrub), 4-7 east (cropland)
    assert c["by_worldcover"]["20 shrub"]["pixels"] == 31 and c["by_worldcover"]["40 cropland"]["pixels"] == 32
    assert c["headline"]["shrub_to_agricultural"] == 1.0 and c["headline"]["grass_to_agricultural"] is None
    assert json.loads((out / "worldcover_compare.json").read_text())["candidate"]["valid_pixels"] == 63
    assert "shrub" in (out / "worldcover_compare.md").read_text()


def test_baseline_vs_candidate_side_by_side(tmp_path, wc_cells):
    base = _map(tmp_path, "base")
    cand = tmp_path / "cand_class.tif"
    arr = np.full((8, 8), 3, np.uint8)  # all other: shrub no longer agricultural
    arr[:, 4:] = 1
    _write(cand, arr, nodata=ND)
    (tmp_path / "cand.json").write_text((tmp_path / "base.json").read_text())
    rep = run(str(cand), str(base), tmp_path / "out")
    h = rep["diff"]["headline"]["shrub_to_agricultural"]
    assert (h["baseline"], h["candidate"], h["change"]) == (1.0, 0.0, -1.0)
    md = to_markdown(rep["candidate"], rep["baseline"])
    assert "baseline" in md and "-100.0 pp" in md


def test_cli_command(tmp_path, wc_cells, capsys):
    m = _map(tmp_path)
    assert main(["worldcover-compare", "--classmap", str(m), "--out-dir", str(tmp_path / "o")]) == 0
    assert "WorldCover" in capsys.readouterr().out
    assert (tmp_path / "o" / "worldcover_compare.json").exists()
    assert main(["worldcover-compare", "--classmap", str(m), "--classmap-json", str(tmp_path / "no.json"),
                 "--out-dir", str(tmp_path / "o")]) == 2
