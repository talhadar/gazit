"""Training-data build — assemble the per-pixel training matrix.

Ties together the two 50m grids for each chip and emits one row per trustworthy
50m pixel:

  - the 8 continuous features from ``lcn.composite`` (the parity contract), and
  - the coarsened 4-class label from ``lcn.labels`` (the categorical path).

A pixel is **valid** — and therefore a training row — only when BOTH hold:
  * label **purity >= threshold** (default 0.60): the 50m cell is not an
    ambiguous mix of classes, and
  * the composite has **>= 1 clear observation** in the cell (``defined_count
    > 0``): the median features are real, not faked from an all-cloudy stack.
(As a numeric guard, rows whose features aren't all finite are also dropped —
e.g. an index whose denominator was exactly zero.)

Empty-composite pixels are thus never emitted as rows; invalid pixels are
simply absent from the training matrix (inference, in Phase 6, instead writes
them as NoData 255).

Each row also carries its **MGRS tile id** as a group key so Phase 5 can split
train/test by tile (GroupKFold) — same-tile chips must never straddle the
split. The chip id is retained too, for debugging.
"""

from __future__ import annotations

import glob
import os

import numpy as np

from . import composite
from . import labels as lbl
from . import source

DEFAULT_PURITY_THRESHOLD = 0.60


def find_label_path(chip_dir: str) -> str:
    """Locate a chip's 10m annual land-cover label raster."""
    hits = glob.glob(os.path.join(chip_dir, f"*{source.LABEL_SUFFIX}"))
    if not hits:
        raise FileNotFoundError(f"no label raster (*{source.LABEL_SUFFIX}) in {chip_dir}")
    return hits[0]


def build_chip_rows(
    chip_dir: str,
    purity_threshold: float = DEFAULT_PURITY_THRESHOLD,
    target_resolution: float = composite.DEFAULT_TARGET_RESOLUTION,
):
    """Build the valid-pixel training rows for one chip.

    Returns
    -------
    X : (n, 8) float32   the feature rows, columns in ``composite.FEATURE_NAMES`` order
    y : (n,) uint8       the 4-class label per row
    purity : (n,) float32   retained per-row label purity (for inspection/filtering)
    """
    features, defined_count, _transform, _crs = composite.build_chip_features(
        chip_dir, target_resolution=target_resolution
    )  # features: (8, h, w); defined_count: (h, w)

    src_labels = lbl.read_label_raster(find_label_path(chip_dir))
    remapped = lbl.remap_labels(src_labels)

    # Coarsen labels on the categorical path using the same 5x5 blocking the
    # continuous composite used, so the two 50m grids are pixel-aligned. The
    # factor comes from the label raster's own native pixel size (10m).
    factor = round(target_resolution / label_native_res(chip_dir))
    labels_50m, purity = lbl.coarsen_labels(remapped, factor=factor)

    if labels_50m.shape != defined_count.shape:
        raise ValueError(
            f"label grid {labels_50m.shape} != feature grid {defined_count.shape} "
            f"for {chip_dir}; the 50m grids are not aligned"
        )

    valid = (
        (purity >= purity_threshold)
        & (defined_count > 0)
        & (labels_50m != lbl.TARGET_NODATA)
        & np.isfinite(features).all(axis=0)
    )

    X = features[:, valid].T.astype(np.float32)  # (n, 8)
    y = labels_50m[valid].astype(np.uint8)       # (n,)
    p = purity[valid].astype(np.float32)         # (n,)
    return X, y, p


def label_native_res(chip_dir: str) -> float:
    """Native pixel size of the label raster (10m for LandCoverNet)."""
    import rasterio

    with rasterio.open(find_label_path(chip_dir)) as src:
        return src.transform.a


def iter_chip_dirs(data_root: str):
    """Yield ``(tile, chip, chip_dir)`` for every downloaded chip under ``data_root``.

    A chip dir is any ``<data_root>/<TILE>/<CHIP>/`` that has both an ``S2``
    time series and a label raster on disk.
    """
    for tile_dir in sorted(glob.glob(os.path.join(data_root, "*"))):
        if not os.path.isdir(tile_dir):
            continue
        tile = os.path.basename(tile_dir)
        for chip_dir in sorted(glob.glob(os.path.join(tile_dir, "*"))):
            if not os.path.isdir(chip_dir):
                continue
            if not os.path.isdir(os.path.join(chip_dir, "S2")):
                continue
            if not glob.glob(os.path.join(chip_dir, f"*{source.LABEL_SUFFIX}")):
                continue
            yield tile, os.path.basename(chip_dir), chip_dir


def build_dataset(
    data_root: str = "data",
    purity_threshold: float = DEFAULT_PURITY_THRESHOLD,
    target_resolution: float = composite.DEFAULT_TARGET_RESOLUTION,
    verbose: bool = True,
):
    """Assemble the full training matrix over every downloaded chip.

    Returns a dict with:
      X       : (N, 8) float32 feature matrix
      y       : (N,) uint8 labels
      groups  : (N,) MGRS tile id per row (str) — the Phase 5 split key
      chips   : (N,) '<tile>/<chip>' per row (debugging)
      purity  : (N,) float32 retained label purity per row
      feature_names, target_names, purity_threshold : the reproducibility contract
    """
    Xs, ys, gs, cs, ps = [], [], [], [], []
    per_class = np.zeros(lbl.N_TARGET_CLASSES, dtype=np.int64)
    n_chips = 0

    for tile, chip, chip_dir in iter_chip_dirs(data_root):
        try:
            X, y, p = build_chip_rows(chip_dir, purity_threshold, target_resolution)
        except (FileNotFoundError, ValueError) as exc:
            if verbose:
                print(f"  ! skip {tile}/{chip}: {exc}")
            continue
        n_chips += 1
        if X.shape[0]:
            Xs.append(X)
            ys.append(y)
            gs.append(np.full(X.shape[0], tile))
            cs.append(np.full(X.shape[0], f"{tile}/{chip}"))
            ps.append(p)
            per_class += np.bincount(y, minlength=lbl.N_TARGET_CLASSES)
        if verbose:
            print(f"  {tile}/{chip}: {X.shape[0]} valid rows")

    if Xs:
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        groups = np.concatenate(gs, axis=0)
        chips = np.concatenate(cs, axis=0)
        purity = np.concatenate(ps, axis=0)
    else:
        X = np.empty((0, composite.N_FEATURES), dtype=np.float32)
        y = np.empty((0,), dtype=np.uint8)
        groups = np.empty((0,), dtype="<U16")
        chips = np.empty((0,), dtype="<U16")
        purity = np.empty((0,), dtype=np.float32)

    if verbose:
        print(f"\nAssembled {X.shape[0]} rows from {n_chips} chip(s):")
        for cid, name in enumerate(lbl.TARGET_NAMES):
            print(f"  {cid} {name:<12} {int(per_class[cid])}")

    return {
        "X": X,
        "y": y,
        "groups": groups,
        "chips": chips,
        "purity": purity,
        "feature_names": np.array(composite.FEATURE_NAMES),
        "target_names": np.array(lbl.TARGET_NAMES),
        "purity_threshold": np.float32(purity_threshold),
        "per_class_counts": per_class,
    }


def save_dataset(path: str, dataset: dict) -> str:
    """Persist the assembled dataset as a compressed ``.npz``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **dataset)
    return path


if __name__ == "__main__":
    import sys

    data_root = sys.argv[1] if len(sys.argv) > 1 else "data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "data/training_matrix.npz"

    ds = build_dataset(data_root)
    save_dataset(out_path, ds)
    print(f"\nWrote {out_path}  X={ds['X'].shape} y={ds['y'].shape}")
