"""Full-tile windowed inference — the inference half of ``train/infer``.

Given a folder of fresh Sentinel-2 scenes (from ``lcn.stac``) and a persisted
model (from ``lcn.train``), this produces a georeferenced 50m land-cover map for
the whole tile. The one rule that matters is **train/inference parity**: the
8-feature vector is built by the *exact same* ``lcn.composite`` core training
used, so the model never sees mismatched inputs.

Pipeline
--------
1. For each scene's per-date folder, ``stack_tile_bands`` resamples that date's
   bands + SCL to the common 50m grid (SWIR/SCL from 20m, the rest from 10m) and
   stacks them — the shared resample-and-stack engine, reused verbatim.
2. Each 50m scene is SCL-masked and reflectance-harmonized by
   ``composite.mask_and_harmonize`` (identical masking rule + BOA-offset logic
   as training), then reduced to a per-pixel **median** by ``composite.median_of``
   and turned into the fixed ``[B02,B03,B04,B08,B11,NDVI,NDWI,NDBI]`` stack by
   ``composite.assemble_features`` — the single place features are constructed.
3. The 8-band 50m composite is written to a GeoTIFF, then classified **in
   rasterio block windows**: each ``(8, h, w)`` block is flattened to
   ``(h·w, 8)``, valid rows predicted, and the class ids reshaped back to
   ``(h, w)``. Memory stays bounded regardless of tile/mosaic size.
4. Pixels with no clear observation all window (an undefined/NaN composite) are
   written as NoData ``255`` — honestly marked, never guessed. The output is a
   single-band uint8 GeoTIFF carrying the composite's CRS and transform.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import rasterio
import xgboost as xgb

from . import composite
from . import labels as lbl
from . import source
from . import train

# stack_tile_bands lives at the repo root (the shared resample-and-stack engine,
# reused for both training composites and inference tiles). Make it importable
# no matter what the caller's working directory is.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import stack_tile_bands  # noqa: E402

PREDICTION_NODATA = int(lbl.TARGET_NODATA)  # 255
STACK_NAME = "stack_50m.tif"


def _scene_dirs(s2_dir: str):
    """Per-date scene folders under ``<s2_dir>`` (each holding one date's bands)."""
    return sorted(d for d in glob.glob(os.path.join(s2_dir, "*")) if os.path.isdir(d))


def _read_stack_bands(stack_path: str):
    """Read a per-date 50m stack, returning ``(dn_bands, scl, transform, crs)``.

    Bands are pulled by their descriptions (set by ``stack_tile_bands``) so the
    order is pinned to ``composite.COMPOSITE_BANDS`` regardless of the stack's
    internal band order.
    """
    with rasterio.open(stack_path) as src:
        index = {name: i + 1 for i, name in enumerate(src.descriptions) if name}
        needed = composite.COMPOSITE_BANDS + [source.MASK_BAND]
        missing = [b for b in needed if b not in index]
        if missing:
            raise ValueError(f"{stack_path} is missing bands {missing}; has {src.descriptions}")
        dn_bands = [src.read(index[b]) for b in composite.COMPOSITE_BANDS]
        scl = src.read(index[source.MASK_BAND])
        return dn_bands, scl, src.transform, src.crs


def build_tile_composite(s2_dir: str, target_resolution: float = composite.DEFAULT_TARGET_RESOLUTION):
    """Build the 50m 8-band feature stack for a whole tile from its scenes.

    Reuses ``stack_tile_bands`` (per scene) + the shared ``lcn.composite`` core,
    so the features are byte-for-byte what training builds.

    Returns ``(features, transform, crs)`` where ``features`` is ``(8, H, W)``
    float32 with NaN wherever the composite is undefined (no clear observation).
    """
    scene_dirs = _scene_dirs(s2_dir)
    if not scene_dirs:
        raise FileNotFoundError(f"no scene folders under {s2_dir}")

    per_date = []
    transform = crs = None
    for scene_dir in scene_dirs:
        stack_path = stack_tile_bands.stack_tile_bands(
            scene_dir, target_resolution=target_resolution, output_name=STACK_NAME
        )
        dn_bands, scl, t, c = _read_stack_bands(stack_path)
        apply_offset = composite.needs_boa_offset(
            composite.scene_date(os.path.basename(scene_dir))
        )
        masked = composite.mask_and_harmonize(dn_bands, scl, apply_offset)
        if per_date and masked.shape != per_date[0].shape:
            raise ValueError(
                f"scene {scene_dir} grid {masked.shape} != {per_date[0].shape}; "
                "all scenes of one tile must share the 50m grid"
            )
        per_date.append(masked)
        if transform is None:
            transform, crs = t, c

    median_50m, _clear_count = composite.median_of(per_date)
    features = composite.assemble_features(median_50m)  # (8, H, W)
    return features, transform, crs


def predict_windowed(features_path: str, out_path: str, model_dir: str = "data/model") -> str:
    """Classify a 50m feature GeoTIFF block-by-block into a class-id raster.

    Reads ``features_path`` in rasterio block windows so memory stays bounded.
    Each block is flattened to ``(N, 8)``; rows with any non-finite feature (an
    undefined composite) are written as NoData ``255`` and never predicted. The
    rest are scored by the persisted booster and their ``argmax`` class written.
    """
    model, metadata = train.load_model(model_dir)
    feature_names = metadata["feature_names"]

    with rasterio.open(features_path) as src:
        if src.count != composite.N_FEATURES:
            raise ValueError(
                f"{features_path} has {src.count} bands, expected {composite.N_FEATURES}"
            )
        profile = src.profile.copy()
        profile.update(
            count=1, dtype="uint8", nodata=PREDICTION_NODATA, compress="deflate"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                block = src.read(window=window)  # (8, h, w)
                _, h, w = block.shape
                flat = block.reshape(composite.N_FEATURES, h * w).T  # (h*w, 8)
                out = np.full(h * w, PREDICTION_NODATA, dtype=np.uint8)
                valid = np.isfinite(flat).all(axis=1)
                if valid.any():
                    dmat = xgb.DMatrix(flat[valid], feature_names=feature_names)
                    proba = model.predict(dmat)  # (n_valid, 4)
                    out[valid] = proba.argmax(axis=1).astype(np.uint8)
                dst.write(out.reshape(h, w), 1, window=window)
            dst.update_tags(
                classes=",".join(f"{i}:{n}" for i, n in enumerate(metadata["target_names"])),
                nodata_class=str(PREDICTION_NODATA),
            )
    return out_path


def classify_tile(
    s2_dir: str,
    out_path: str,
    model_dir: str = "data/model",
    features_path: str | None = None,
    target_resolution: float = composite.DEFAULT_TARGET_RESOLUTION,
    verbose: bool = True,
) -> str:
    """End-to-end: scenes -> 50m composite -> windowed prediction GeoTIFF.

    ``features_path`` (the intermediate 8-band composite) defaults to a sibling
    of ``out_path``; it is retained as the auditable inference feature artifact.
    """
    if features_path is None:
        features_path = os.path.join(
            os.path.dirname(os.path.abspath(out_path)), "features_50m.tif"
        )

    features, transform, crs = build_tile_composite(s2_dir, target_resolution)
    composite.write_features_geotiff(features_path, features, transform, crs)
    if verbose:
        defined = int(np.isfinite(features[0]).sum())
        _, H, W = features.shape
        print(f"composite: {W}x{H} @ {transform.a:g}m  crs={crs}")
        print(f"  defined 50m cells (>=1 clear obs): {defined}/{H * W}")

    predict_windowed(features_path, out_path, model_dir)
    if verbose:
        with rasterio.open(out_path) as dst:
            pred = dst.read(1)
        counts = np.bincount(pred.ravel(), minlength=256)
        print(f"\nWrote {out_path}")
        for cid, name in enumerate(lbl.TARGET_NAMES):
            print(f"  {cid} {name:<12} {int(counts[cid])}")
        print(f"  {PREDICTION_NODATA} NoData       {int(counts[PREDICTION_NODATA])}")
    return out_path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Full-tile windowed land-cover inference.")
    ap.add_argument("s2_dir", help="folder of per-date Sentinel-2 scene subfolders (from lcn.stac)")
    ap.add_argument("out_path", help="output prediction GeoTIFF path")
    ap.add_argument("--model-dir", default="data/model")
    ap.add_argument("--resolution", type=float, default=composite.DEFAULT_TARGET_RESOLUTION)
    args = ap.parse_args()

    classify_tile(
        args.s2_dir, args.out_path, model_dir=args.model_dir,
        target_resolution=args.resolution,
    )
