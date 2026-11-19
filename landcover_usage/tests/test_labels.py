from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from landcover.config import load_config
from landcover.labels import (Grid, build_labels, combine, map_codes, read_aligned, source_mapping,
                              worldcover_cells)

CFG = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
ND = 255


def test_mapping_from_config():
    wc = source_mapping(CFG, "worldcover")
    assert wc[80] == 0 and wc[40] == 1 and wc[50] == 2 and wc[10] == 3 and 90 not in wc
    es = source_mapping(CFG, "esri")
    assert es[1] == 0 and es[5] == 1 and es[7] == 2 and es[2] == 3 and 4 not in es and 10 not in es


def test_map_codes_excludes_unmapped_and_nodata():
    out = map_codes(np.array([80, 90, 0, 50]), source_mapping(CFG, "worldcover"), ND)
    assert out.tolist() == [0, ND, ND, 2]


def test_consensus_keeps_only_agreement_and_drops_exclusions():
    wc = np.array([80, 80, 40, 90, 50, 10])
    es = np.array([1, 5, 5, 1, 4, 10])
    assert combine({"worldcover": wc, "esri": es}, CFG).tolist() == [0, ND, 1, ND, ND, ND]


def test_worldcover_cells():
    assert worldcover_cells((32.1, 30.2, 33.0, 31.0)) == ["N30E030"]
    assert worldcover_cells((29.5, 29.5, 30.5, 30.5)) == ["N27E027", "N27E030", "N30E027", "N30E030"]


def _tif(path, arr, transform, crs):
    with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=1, height=arr.shape[0],
                       width=arr.shape[1], crs=crs, transform=transform) as d:
        d.write(arr, 1)


def test_read_aligned_resamples_nearest_and_fills_gaps(tmp_path):
    crs = CRS.from_epsg(32636)
    # source at 20 m, destination grid at 10 m
    _tif(tmp_path / "a.tif", np.array([[80, 0], [40, 0]], dtype=np.uint8), from_origin(0, 40, 20, 20), crs)
    _tif(tmp_path / "b.tif", np.array([[10, 50], [10, 50]], dtype=np.uint8), from_origin(0, 40, 20, 20), crs)
    grid = Grid(from_origin(0, 40, 10, 10), crs, (4, 4))
    out = read_aligned([str(tmp_path / "a.tif"), str(tmp_path / "b.tif")], grid)
    assert out[0, 0] == 80 and out[1, 1] == 80 and out[3, 0] == 40
    assert out[0, 3] == 50  # gap in first filled by second


class Fake:
    def __init__(self, name, arr):
        self.name, self.arr = name, arr

    def read(self, tile, year, grid):
        return self.arr


def test_build_labels_writes_aligned_rasters_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    grid = Grid(from_origin(0, 4, 1, 1), CRS.from_epsg(32636), (4, 4))
    wc = np.full((4, 4), 80, np.uint8); wc[0] = 40
    es = np.full((4, 4), 1, np.uint8); es[0] = 5; es[1, 0] = 5
    srcs = [Fake("worldcover", wc), Fake("esri", es)]
    out = build_labels("36RUV", 2021, CFG, srcs, grid)
    with rasterio.open(out) as d:
        lab = d.read(1)
        assert d.transform == grid.transform and d.nodata == ND
    assert (lab[0] == 1).all() and lab[1, 0] == ND and lab[1, 1] == 0
    codes = out.with_name("36RUV_2021_codes.tif")
    with rasterio.open(codes) as d:
        assert d.count == 2 and d.read(1)[0, 0] == 40 and d.read(2)[1, 0] == 5
    mtime = out.stat().st_mtime
    build_labels("36RUV", 2021, CFG, srcs, grid)
    assert out.stat().st_mtime == mtime


# ---- Phase 13: hand labels and agricultural-context trees ----
import json

import pytest

from landcover.labels import (apply_hand_labels, exclude_context_trees, load_hand_polygons,
                              rasterize_hand_labels)


def _cfg(tmp_path, polys=None, radius=0, kinds=None):
    upd = {"agri_context": CFG.agri_context.model_copy(update={"radius_m": radius})}
    if polys is not None:
        f = tmp_path / "hand.geojson"
        f.write_text(json.dumps({"type": "FeatureCollection", "features": polys}))
        upd["hand_labels"] = CFG.hand_labels.model_copy(update={"path": f})
    return CFG.model_copy(update=upd)


def _poly(hid, kind, x0, y0, x1, y1):
    return {"type": "Feature", "properties": {"id": hid, "kind": kind},
            "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}


def test_hand_polygon_validation(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        load_hand_polygons(_cfg(tmp_path, [_poly(1, "swamp", 0, 0, 1, 1)]).hand_labels.path, CFG)
    with pytest.raises(ValueError, match="duplicate"):
        load_hand_polygons(_cfg(tmp_path, [_poly(1, "orchard", 0, 0, 1, 1), _poly(1, "greenhouse", 0, 0, 1, 1)]).hand_labels.path, CFG)
    with pytest.raises(ValueError, match="id"):
        load_hand_polygons(_cfg(tmp_path, [_poly(0, "orchard", 0, 0, 1, 1)]).hand_labels.path, CFG)


def test_hand_labels_override_weak_and_keep_id():
    label = np.array([[3, 2, ND, 0]], np.uint8)
    hand_class = np.array([[1, 1, 1, ND]], np.uint8)
    assert apply_hand_labels(label, hand_class, ND).tolist() == [[1, 1, 1, 0]]


def test_context_trees_excluded_near_crops_only():
    # row: crop, tree, tree, tree(far), other(non-tree)
    label = np.array([[1, 3, 3, 3, 3]], np.uint8)
    wc = np.array([[40, 10, 10, 10, 60]])
    es = np.array([[5, 2, 2, 2, 8]])
    cfg = CFG.model_copy(update={"agri_context": CFG.agri_context.model_copy(update={"radius_m": 15})})
    out = exclude_context_trees(label, {"worldcover": wc, "esri": es}, np.zeros(label.shape, bool), cfg, 10.0)
    assert out.tolist() == [[1, ND, 3, 3, 3]]  # only the tree within 15 m of cropland is dropped
    prot = np.array([[False, True, False, False, False]])
    out = exclude_context_trees(label, {"worldcover": wc, "esri": es}, prot, cfg, 10.0)
    assert out[0, 1] == 3  # hand-labelled pixels are protected


def test_rasterize_hand_labels_in_tile_crs():
    from rasterio.warp import transform
    crs = CRS.from_epsg(32636)
    grid = Grid(from_origin(500000, 3500000, 10, 10), crs, (10, 10))
    lon, lat = transform(crs, "EPSG:4326", [500020, 500060], [3499980, 3499940])
    poly = _poly(7, "greenhouse", lon[0], lat[1], lon[1], lat[0])
    ids, cls = rasterize_hand_labels([(poly["geometry"], 7, 1)], grid, ND)
    assert ids.max() == 7 and (ids > 0).sum() == (cls == 1).sum() > 0 and ids[0, 0] == 0 and cls[0, 0] == ND


def test_build_labels_with_hand_labels_and_rebuild_on_change(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path / "d"))
    grid = Grid(from_origin(0, 4, 1, 1), CRS.from_epsg(32636), (4, 4))
    wc = np.full((4, 4), 60, np.uint8); es = np.full((4, 4), 8, np.uint8)  # all "other"
    srcs = [Fake("worldcover", wc), Fake("esri", es)]
    # polygon in tile CRS coords is converted from WGS84; build it from the grid centre
    from rasterio.warp import transform
    lon, lat = transform(grid.crs, "EPSG:4326", [0.1, 1.9], [3.9, 2.1])
    cfg = _cfg(tmp_path, [_poly(5, "orchard", lon[0], lat[1], lon[1], lat[0])])
    out = build_labels("36RUV", 2021, cfg, srcs, grid)
    with rasterio.open(out) as d:
        lab = d.read(1); fp = d.tags()["inputs_hash"]
    with rasterio.open(out.with_name("36RUV_2021_hand.tif")) as d:
        hand = d.read(1)
    assert (lab[hand == 5] == 1).all() and (hand == 5).any() and (lab[hand == 0] == 3).all()
    # editing the hand file triggers a rebuild
    cfg.hand_labels.path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    build_labels("36RUV", 2021, cfg, srcs, grid)
    with rasterio.open(out) as d:
        assert d.tags()["inputs_hash"] != fp and (d.read(1) == 3).all()
