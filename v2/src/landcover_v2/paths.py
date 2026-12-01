"""v2 artifact locations; everything lives under v2-specific names so v1 outputs are never touched.
Samples are under the ``v2_samples`` kind, built-up labels beside the v1 labels (``labels`` kind)."""
from __future__ import annotations

from landcover.config import Config
from landcover.paths import artifact, labels_dir, predictions_dir
from landcover.runs import allocate_run, utc_stamp
from landcover.storage import Ref


def samples_dir() -> Ref:
    return artifact("v2_samples")


def sample_part_path(tile: str, year: int, key: str) -> Ref:
    return samples_dir() / f"parts/{tile}_{year}_{key}.parquet"


def sample_table_path(year: int, key: str) -> Ref:
    return samples_dir() / f"samples_{year}_{key}.parquet"


def new_run(cfg: Config) -> Ref:
    return allocate_run(f"v2_{utc_stamp()}_{cfg.hash()[:8]}")


def new_builtup_run(key: str) -> Ref:
    """Stage-2 run: ``v2b_<utc time>_<sample key>`` (stage-1 runs are ``v2_...``)."""
    return allocate_run(f"v2b_{utc_stamp()}_{key[:8]}")


def single_predictions_dir(run) -> Ref:
    """``predictions/<run_id>/single``: stage-1 (single-image) predictions."""
    return predictions_dir(run) / "single"


def seasonal_predictions_dir(run) -> Ref:
    """``predictions/<run_id>/seasonal``: seasonal stage-1 predictions."""
    return predictions_dir(run) / "seasonal"


def refined_predictions_dir(refine_run) -> Ref:
    """``predictions/<refine_run_id>/refined``: stage-1 + stage-2 predictions, keyed by the stage-2 run."""
    return predictions_dir(refine_run) / "refined"


def builtup_fraction_path(tile: str, year: int) -> Ref:
    """Per-pixel building-footprint area fraction (float32) on the tile's 10 m grid."""
    return labels_dir(tile) / f"{tile}_{year}_builtup_fraction.tif"


def builtup_label_path(tile: str, year: int) -> Ref:
    """uint8, band 1 = 3-state label (1 building, 0 other human-made, 255 unlabelled), band 2 = infrastructure mask."""
    return labels_dir(tile) / f"{tile}_{year}_builtup_label.tif"


def builtup_sample_part_path(tile: str, year: int, key: str) -> Ref:
    return samples_dir() / f"builtup/parts/{tile}_{year}_{key}.parquet"


def builtup_sample_table_path(year: int, key: str) -> Ref:
    return samples_dir() / f"builtup/samples_{year}_{key}.parquet"
