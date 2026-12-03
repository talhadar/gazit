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
