"""Preview PNG: imagery with the labels drawn over it, beside the footprint fraction."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.windows import Window

from landcover.paths import composite_path

from .config import Config
from .paths import (agricultural_fraction_path, building_fraction_path, label_path, other_check_path, other_human_made_fraction_path,
                    water_share_path)

BUILDING_RGBA = (0.91, 0.25, 0.17, 0.75)
OTHER_HUMAN_MADE_RGBA = (0.15, 0.45, 0.95, 0.75)
WATER_RGBA = (0.0, 0.85, 0.85, 0.75)
AGRICULTURAL_RGBA = (0.35, 0.75, 0.2, 0.6)
OTHER_RGBA = (0.95, 0.8, 0.3, 0.45)


def overlay(rgb: np.ndarray, label: np.ndarray, building_code: int, ohm_code: int | None = None,
            water_code: int | None = None, agri_code: int | None = None, other_code: int | None = None) -> np.ndarray:
    """(H, W, 3) float image with building pixels blended in red, other_human_made in blue, water in cyan,
    agricultural in green and other in yellow."""
    out = rgb.copy()
    for code, rgba in ((other_code, OTHER_RGBA), (agri_code, AGRICULTURAL_RGBA), (building_code, BUILDING_RGBA), (ohm_code, OTHER_HUMAN_MADE_RGBA), (water_code, WATER_RGBA)):
        if code is None:
            continue
        m = label == code
        out[m] = (1 - rgba[3]) * out[m] + rgba[3] * np.array(rgba[:3])
    return out


def render_preview(rgb: np.ndarray, fraction: np.ndarray, label: np.ndarray, building_code: int, out, title: str = "",
                   ohm_fraction: np.ndarray | None = None, ohm_code: int | None = None,
                   water_code: int | None = None, scl_share: np.ndarray | None = None,
                   agri_fraction: np.ndarray | None = None, agri_code: int | None = None,
                   other_code: int | None = None, check: np.ndarray | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = (3 if ohm_fraction is None else 4) + (agri_fraction is not None) + (scl_share is not None) + (check is not None)
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 6.5), sharex=True, sharey=True)
    ax[0].imshow(rgb); ax[0].set_title(f"{title} imagery")
    ax[1].imshow(overlay(rgb, label, building_code, ohm_code, water_code, agri_code, other_code), interpolation="nearest")
    ax[1].set_title("labels over imagery (red = building, blue = other human-made, cyan = water, green = agricultural, yellow = other)")
    im = ax[2].imshow(fraction, cmap="magma", vmin=0, vmax=1, interpolation="nearest"); ax[2].set_title("building footprint fraction")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    if ohm_fraction is not None:
        im = ax[3].imshow(ohm_fraction, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax[3].set_title("roads / rail / infrastructure fraction")
        fig.colorbar(im, ax=ax[3], fraction=0.046)
    if agri_fraction is not None:
        i = 4 if ohm_fraction is not None else 3
        im = ax[i].imshow(agri_fraction, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
        ax[i].set_title("farmland fraction (roads / buildings / water inside keep their class)")
        fig.colorbar(im, ax=ax[i], fraction=0.046)
    if check is not None:
        i = 3 + (ohm_fraction is not None) + (agri_fraction is not None)
        im = ax[i].imshow(check, cmap="Reds", vmin=0, vmax=3, interpolation="nearest")
        ax[i].set_title("WorldCover / Esri check (1 WorldCover, 2 Esri, 3 both say crop or built-up)")
        fig.colorbar(im, ax=ax[i], fraction=0.046)
    if scl_share is not None:
        im = ax[-1].imshow(scl_share, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax[-1].set_title("SCL water share of the month (blank: no valid observation)")
        fig.colorbar(im, ax=ax[-1], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110, format="png")
    plt.close(fig)


def preview_png(tile: str, cfg: Config, month: int, out, window: tuple[int, int, int, int] | None = None) -> None:
    win = Window(*window) if window else None
    with composite_path(tile, cfg.year, month).read() as p, rasterio.open(p) as ds:
        rgb = ds.read([3, 2, 1], window=win).astype(np.float32)
    rgb = np.clip(np.moveaxis(rgb, 0, -1) / 3000, 0, 1) ** 0.8
    with label_path(tile, cfg.year, month).read() as p, rasterio.open(p) as ds:
        label = ds.read(1, window=win)
    with building_fraction_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
        fraction = ds.read(1, window=win)
    with other_human_made_fraction_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
        ohm = ds.read(1, window=win)
    with agricultural_fraction_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
        agri = ds.read(1, window=win)
    check = None
    if other_check_path(tile, cfg.year).exists():
        with other_check_path(tile, cfg.year).read() as p, rasterio.open(p) as ds:
            c = ds.read(window=win)
        check = c[0].astype(np.uint8) + 2 * c[1].astype(np.uint8)
    scl = None
    if water_share_path(tile, cfg.year, month).exists():
        with water_share_path(tile, cfg.year, month).read() as p, rasterio.open(p) as ds:
            scl = ds.read(1, window=win)
    codes = cfg.classes.codes
    render_preview(rgb, fraction, label, codes["building"], out, f"{tile} {cfg.year}{month:02d}",
                   ohm, codes["other_human_made"], codes["water"], scl, agri, codes["agricultural"], codes["other"], check)
