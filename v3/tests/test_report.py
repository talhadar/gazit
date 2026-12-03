import json

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

from landcover_v3.cli import main
from landcover_v3.config import Config
from landcover_v3.labels import compose_month, static_fingerprint
from landcover_v3.paths import (agricultural_fraction_path, building_fraction_path, label_path, osm_water_fraction_path, other_check_path,
                                other_human_made_fraction_path, report_json_path, report_md_path, water_share_path)
from landcover_v3.raster import Grid, write_cog
from landcover_v3.report import REASONS, left_out_masks, pick_windows, render_markdown, build_report, summarise_tile
from conftest import local, make_cfg

G = Grid(from_origin(0, 100, 10, 10), CRS.from_epsg(32636), (10, 10))


def cfg_with(**labels) -> Config:
    base = make_cfg()
    return Config.model_validate({**base.model_dump(mode="json"), "labels": labels})


def row(*v):
    return np.array([v], np.float32)


def test_reasons_are_exclusive_and_account_for_every_untrained_pixel():
    cfg = make_cfg()
    #        sclNaN  disagree  mixed  wc    es    both  other  building
    b = row(0, 0, 0.2, 0, 0, 0, 0, 1)
    z = row(0, 0, 0, 0, 0, 0, 0, 0)
    w = row(0, 1, 0, 0, 0, 0, 0, 0)
    scl = row(np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    wc, es = row(0, 0, 0, 1, 0, 1, 0, 0), row(0, 0, 0, 0, 1, 1, 0, 0)
    train, _ = compose_month(b, z, z, w, scl, cfg, (wc + es) > 0)
    m = left_out_masks(b, z, z, w, scl, wc, es, train, cfg)
    assert [int(m[r][0].tolist().index(True)) for r in REASONS] == [0, 1, 2, 3, 4, 5]
    assert sum(int(x.sum()) for x in m.values()) == int((train == 255).sum()) == 6
    assert train.tolist() == [[255] * 6 + [4, 2]]


def test_summary_flags_classes_below_min_class_pixels_and_averages_months():
    cfg = cfg_with(min_class_pixels=10)
    month = lambda water, other: {"classes": {"water": water, "agricultural": 0, "building": 0, "other_human_made": 0, "other": other},
                                  "left_out": {r: 0 for r in REASONS}, "not_trained": 0}
    s = summarise_tile("36RUV", "train", {1: month(4, 100), 2: month(20, 100)}, 1000, [3], cfg)
    assert s["classes"]["water"] == {"pixels_per_month": 12.0, "share": 0.012, "min": 4, "max": 20, "skipped": False}
    assert s["classes"]["agricultural"]["skipped"] and not s["classes"]["other"]["skipped"]
    assert s["months_built"] == [1, 2] and s["months_missing"] == [3]


def test_pick_windows_prefers_class_diverse_windows_and_ignores_unlabelled():
    cfg = make_cfg()
    t = np.full((8, 8), 255, np.uint8)
    t[:4, :4] = 4                 # one class
    t[:4, 4:] = np.tile([2, 3, 1, 4], (4, 1))   # four classes
    t[4:, :4] = 255               # unlabelled
    t[4:, 4:] = np.tile([0, 4], (4, 2))
    assert pick_windows(t, cfg, 2, 4) == [(4, 0, 4, 4), (4, 4, 4, 4)]
    assert pick_windows(t, cfg, 5, 4)[-1] == (0, 0, 4, 4) and len(pick_windows(t, cfg, 5, 4)) == 3


def _tile(cfg, months=(6,)):
    fp = static_fingerprint(cfg)
    zero = np.zeros(G.shape, np.float32)
    bld = zero.copy(); bld[0, 0] = 1
    for p, arr, name in ((building_fraction_path, bld, "building_fraction"), (other_human_made_fraction_path, zero, "x"),
                         (agricultural_fraction_path, zero, "y"), (osm_water_fraction_path, zero, "z")):
        write_cog(p("36RUV", 2021), arr, G, [name], dtype="float32", tags={"inputs_hash": fp})
    chk = np.zeros((2, *G.shape), np.uint8); chk[0, 5:, :] = 1     # WorldCover vetoes the bottom half
    write_cog(other_check_path("36RUV", 2021), chk, G, ["worldcover_check", "esri_check"])
    for m in months:
        write_cog(water_share_path("36RUV", 2021, m), zero, G, ["water_share"], dtype="float32", tags={"inputs_hash": "s"})
        train, score = compose_month(bld, zero, zero, zero, zero, cfg, chk.any(axis=0))
        write_cog(label_path("36RUV", 2021, m), np.stack([train, score]), G, ["label", "label_score"], nodata=255)


def test_build_report_writes_json_and_markdown_with_counts_reasons_and_provenance():
    cfg = cfg_with(min_class_pixels=1)
    _tile(cfg, months=(5, 6))
    rep = build_report(["36RUV"], cfg, previews=False)
    t = rep["tiles"][0]
    assert t["role"] == "train" and t["months_built"] == [5, 6] and t["months_missing"] == [1, 2, 3, 4, 7, 8, 9, 10, 11, 12]
    assert t["classes"]["building"]["pixels_per_month"] == 1 and t["classes"]["other"]["pixels_per_month"] == 49
    assert t["classes"]["water"]["skipped"] and not t["classes"]["building"]["skipped"]
    assert t["left_out"]["worldcover_check"]["pixels_per_month"] == 50 and t["left_out"]["esri_check"]["pixels_per_month"] == 0
    assert t["not_trained"]["pixels_per_month"] == 50
    on_disk = json.loads(local(report_json_path()).read_text())
    assert on_disk["config"]["osm_snapshot"] == "2021-07-01" and on_disk["config"]["label_fingerprint"] == cfg.label_fingerprint()
    assert "building=*" in on_disk["config"]["tags"]["building"]
    md = local(report_md_path()).read_text()
    assert "2021-07-01" in md and "36RUV" in md and "*skipped*" in md and "worldcover_check" in md and "WorldCover codes [40, 50]" in md


def test_report_cli_fails_cleanly_without_labels(tmp_path, capsys):
    cfg = make_cfg()
    p = tmp_path / "c.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert main(["report", "-c", str(p), "-t", "36RUV", "--no-previews"]) == 1


def test_previews_are_written_for_the_most_diverse_windows(monkeypatch):
    cfg = Config.model_validate({**make_cfg().model_dump(mode="json"), "report": {"previews_per_tile": 2, "preview_size": 16, "preview_month": 6}})
    big = Grid(from_origin(0, 320, 10, 10), CRS.from_epsg(32636), (32, 32))
    train = np.full(big.shape, 4, np.uint8)
    train[:16, 16:] = np.tile([2, 3, 1, 4], (16, 4))
    write_cog(label_path("36RUV", 2021, 6), np.stack([train, train]), big, ["label", "label_score"], nodata=255)
    seen = []
    import landcover_v3.preview as pv
    monkeypatch.setattr(pv, "preview_png", lambda tile, c, m, out, window: (seen.append(window), open(out, "wb").write(b"\x89PNG")))
    from landcover_v3.report import make_previews
    out = make_previews("36RUV", cfg)
    assert seen[0] == (16, 0, 16, 16) and len(out) == 2 and all("_s16.png" in o for o in out)
