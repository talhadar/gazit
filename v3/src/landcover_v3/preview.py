"""Preview PNG: imagery with the labels drawn over it, beside the footprint fraction."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.windows import Window

from landcover.paths import composite_path

from .config import Config
from .paths import building_fraction_path, label_path

BUILDING_RGBA = (0.91, 0.25, 0.17, 0.75)


def overlay(rgb: np.ndarray, label: np.ndarray, building_code: int) -> np.ndarray:
    """(H, W, 3) float image with building pixels blended in red."""
    out = rgb.copy()
    m = label == building_code
    a = BUILDING_RGBA[3]
    out[m] = (1 - a) * out[m] + a * np.array(BUILDING_RGBA[:3])
    return out


def render_preview(rgb: np.ndarray, fraction: np.ndarray, label: np.ndarray, building_code: int, out, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5), sharex=True, sharey=True)
    ax[0].imshow(rgb); ax[0].set_title(f"{title} imagery")
    ax[1].imshow(overlay(rgb, label, building_code), interpolation="nearest"); ax[1].set_title("labels over imagery (red = building)")
    im = ax[2].imshow(fraction, cmap="magma", vmin=0, vmax=1, interpolation="nearest"); ax[2].set_title("building footprint fraction")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def preview_png(tile: str, cfg: Config, month: int, out, window: tuple[int, int, int, int] | None = None) -> None:
    win = Window(*window) if window else None
    with composite_path(tile, cfg.year, month).read() as p, rasterio.open(p) as ds:
        rgb = ds.read([3, 2, 1], window=win).astype(np.float32)
    rgb = np.clip(np.moveaxis(rgb, 0, -1) / 3000, 0, 1) ** 0.8
    with label_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
        label = ds.read(1, window=win)
    with building_fraction_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
        fraction = ds.read(1, window=win)
    render_preview(rgb, fraction, label, cfg.classes.codes["building"], out, f"{tile} {cfg.year}{month:02d}")
