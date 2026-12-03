import numpy as np

from landcover_v3.preview import overlay, render_preview


def test_overlay_tints_only_building_pixels():
    rgb = np.zeros((2, 2, 3), np.float32)
    lab = np.array([[2, 255], [255, 2]], np.uint8)
    out = overlay(rgb, lab, 2)
    assert out[0, 1].sum() == 0 and out[0, 0, 0] > 0.5 and out[1, 0].sum() == 0
    assert rgb.sum() == 0  # input untouched


def test_render_preview_writes_png(tmp_path):
    p = tmp_path / "p.png"
    render_preview(np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.float32), np.full((8, 8), 255, np.uint8), 2, p)
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_overlay_colours_other_human_made_distinct_from_building():
    rgb = np.zeros((1, 3, 3), np.float32)
    out = overlay(rgb, np.array([[2, 3, 255]], np.uint8), 2, 3)
    assert out[0, 0, 0] > out[0, 0, 2] and out[0, 1, 2] > out[0, 1, 0] and out[0, 2].sum() == 0


def test_render_preview_with_other_human_made_panel(tmp_path):
    p = tmp_path / "p.png"
    z = np.zeros((8, 8), np.float32)
    render_preview(np.zeros((8, 8, 3), np.float32), z, np.full((8, 8), 3, np.uint8), 2, p, ohm_fraction=z, ohm_code=3)
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_overlay_colours_water_cyan_and_render_with_scl_panel(tmp_path):
    out = overlay(np.zeros((1, 2, 3), np.float32), np.array([[0, 255]], np.uint8), 2, 3, 0)
    assert out[0, 0, 1] > 0.5 and out[0, 0, 2] > 0.5 and out[0, 0, 0] == 0 and out[0, 1].sum() == 0
    p = tmp_path / "p.png"
    z = np.zeros((8, 8), np.float32)
    render_preview(np.zeros((8, 8, 3), np.float32), z, np.full((8, 8), 0, np.uint8), 2, p, ohm_fraction=z, ohm_code=3,
                   water_code=0, scl_share=z)
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_overlay_colours_agricultural_green_and_renders_its_panel(tmp_path):
    rgb = np.full((2, 2, 3), 0.5, np.float32)
    label = np.array([[1, 2], [255, 255]], np.uint8)
    out = overlay(rgb, label, 2, agri_code=1)
    assert out[0, 0, 1] > out[0, 0, 0] and out[0, 1, 0] > out[0, 1, 1] and (out[1] == 0.5).all()
    render_preview(rgb, np.zeros((2, 2), np.float32), label, 2, tmp_path / "p.png", ohm_fraction=np.zeros((2, 2), np.float32),
                   agri_fraction=np.ones((2, 2), np.float32), agri_code=1)
    assert (tmp_path / "p.png").stat().st_size > 0


def test_overlay_colours_other_yellow_and_renders_the_check_panel(tmp_path):
    out = overlay(np.zeros((1, 2, 3), np.float32), np.array([[4, 255]], np.uint8), 2, other_code=4)
    assert out[0, 0, 0] > 0.3 and out[0, 0, 1] > 0.3 and out[0, 0, 2] < out[0, 0, 0] and out[0, 1].sum() == 0
    z = np.zeros((8, 8), np.float32)
    p = tmp_path / "p"          # no extension: the PNG format is explicit
    render_preview(np.zeros((8, 8, 3), np.float32), z, np.full((8, 8), 4, np.uint8), 2, p, ohm_fraction=z, agri_fraction=z,
                   scl_share=z, other_code=4, check=np.full((8, 8), 3, np.uint8))
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
