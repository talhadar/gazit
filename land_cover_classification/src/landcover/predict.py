"""Blocked prediction on one of the user's GeoTIFFs.

The image is processed in BLOCK_SIZE x BLOCK_SIZE blocks. Each block is read with HALO
pixels of real context on every side (clipped at the image edge), featurized, predicted,
and the halo is cropped away, so the result is identical to featurizing the whole image
at once. Classes are written block by block into an in-memory GeoTIFF, which is copied
to the final Cloud-Optimized GeoTIFF at the end; nothing else touches the disk.
"""

import glob
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.windows import Window

from landcover.bundle import Bundle
from landcover.classes import CLASS_COLORS, NODATA
from landcover.features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    HALO,
    compute_features,
    to_storage,
)
from landcover.imagery import (
    NoUsablePixelsError,
    Scene,
    count_out_of_range,
    read_user_tif,
    resolve_apply_offset,
    validate_user_tif,
    warn_if_out_of_range,
)

BLOCK_SIZE = 1024
# Internal tile size of the output; BLOCK_SIZE is a multiple so each tile is written once.
TILE_SIZE = 512
OVERVIEW_FACTORS = (2, 4, 8, 16, 32)

ProgressCallback = Callable[[int, int], None]


class IncompatibleModelError(ValueError):
    """The model bundle was trained with a different feature set than the feature module."""


def check_bundle_compatible(bundle: Bundle) -> None:
    if bundle.feature_version != FEATURE_VERSION:
        raise IncompatibleModelError(
            f"Model was trained with feature version {bundle.feature_version!r}, "
            f"but the feature module is {FEATURE_VERSION!r}; retrain the model"
        )
    if list(bundle.feature_names) != list(FEATURE_NAMES):
        raise IncompatibleModelError(
            "Model feature list does not match the feature module "
            f"(version {FEATURE_VERSION!r}); retrain the model"
        )


TIF_SUFFIXES = (".tif", ".tiff")
OUTPUT_SUFFIX = "_landcover.tif"


def expand_inputs(specs: list[str]) -> list[Path]:
    """Resolve files, folders (their .tif/.tiff files) and glob patterns to a sorted unique list."""
    found: set[Path] = set()
    for spec in specs:
        path = Path(spec)
        if path.is_dir():
            found.update(p for p in path.iterdir() if p.suffix.lower() in TIF_SUFFIXES)
        elif path.is_file():
            found.add(path)
        else:
            found.update(Path(p) for p in glob.glob(spec) if Path(p).is_file())
    return sorted(found)


def derive_output_path(input_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{input_path.stem}{OUTPUT_SUFFIX}"


def iter_blocks(
    width: int, height: int, block_size: int, halo: int
) -> Iterator[tuple[Window, Window, tuple[slice, slice]]]:
    """Yield (core window, read window with halo, core slices within the read window)."""
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            core = Window(col, row, min(block_size, width - col), min(block_size, height - row))
            r0, c0 = max(0, row - halo), max(0, col - halo)
            r1 = min(height, row + core.height + halo)
            c1 = min(width, col + core.width + halo)
            read = Window(c0, r0, c1 - c0, r1 - r0)
            crop = (slice(row - r0, row - r0 + core.height), slice(col - c0, col - c0 + core.width))
            yield core, read, crop


def classify_scene(scene: Scene, bundle: Bundle, crop: tuple[slice, slice]) -> np.ndarray:
    """Class codes for the `crop` part of a scene; masked pixels are NODATA."""
    valid = scene.valid[crop]
    classes = np.full(valid.shape, NODATA, dtype=np.uint8)
    if valid.any():
        features = compute_features(scene)[(slice(None), *crop)]
        # Same float16 precision the model was trained on.
        X = to_storage(features[:, valid].T).astype(np.float32)
        classes[valid] = np.argmax(bundle.booster.predict(X), axis=1).astype(np.uint8)
    return classes


def predict_file(
    input_path: str | Path,
    bundle: Bundle,
    output_path: str | Path,
    *,
    overwrite: bool = False,
    block_size: int = BLOCK_SIZE,
    progress: ProgressCallback | None = None,
    apply_offset: bool | None = None,
) -> Counter:
    """Classify a GeoTIFF into a class COG on the same grid; return pixel counts per code.

    `apply_offset` forces the +1000 baseline offset on/off; None decides from the file name.
    """
    input_path, output_path = Path(input_path), Path(output_path)
    check_bundle_compatible(bundle)
    if output_path.resolve() == input_path.resolve():
        raise ValueError("Output path must differ from the input path")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists; pass --overwrite to replace it")

    band_layout = tuple(bundle.band_layout)
    apply_offset = resolve_apply_offset(input_path, apply_offset)
    with rasterio.open(input_path) as src:
        validate_user_tif(src, band_layout)
        width, height, crs, transform = src.width, src.height, src.crs, src.transform

    blocks = list(iter_blocks(width, height, block_size, HALO))
    counts: Counter = Counter()
    out_of_range = total_values = 0
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "width": width,
        "height": height,
        "crs": crs,
        "transform": transform,
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": TILE_SIZE,
        "blockysize": TILE_SIZE,
        "compress": "deflate",
        "photometric": "palette",
    }
    with MemoryFile() as mem:
        with mem.open(**profile) as tmp:
            # The palette must be attached before any pixel data is written.
            tmp.write_colormap(1, CLASS_COLORS)
            for i, (core, read, crop) in enumerate(blocks, start=1):
                scene = read_user_tif(
                    input_path,
                    band_layout,
                    tuple(bundle.invalid_scl),
                    window=read,
                    apply_offset=apply_offset,
                )
                n_out, n_total = count_out_of_range(scene, crop)
                out_of_range += n_out
                total_values += n_total
                classes = classify_scene(scene, bundle, crop)
                tmp.write(classes, 1, window=core)
                counts.update(dict(zip(*np.unique(classes, return_counts=True))))
                if progress is not None:
                    progress(i, len(blocks))
            factors = [f for f in OVERVIEW_FACTORS if max(width, height) / f >= TILE_SIZE / 2]
            if factors:
                tmp.build_overviews(factors, Resampling.mode)

        if total_values == 0:
            raise NoUsablePixelsError(
                f"{input_path.name}: no usable pixels (all cloud, shadow, saturated or no-data)"
            )
        warn_if_out_of_range(out_of_range, total_values, input_path.name)

        # Overviews are already built in memory, so the COG driver needs no temp files.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with mem.open() as tmp:
            rasterio.shutil.copy(
                tmp,
                output_path,
                driver="COG",
                compress="DEFLATE",
                blocksize=TILE_SIZE,
                overviews="FORCE_USE_EXISTING",
            )
    return Counter({int(k): int(v) for k, v in counts.items()})
