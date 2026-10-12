"""Self-describing model bundle: one JSON file holding the LightGBM model and its metadata."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb

BUNDLE_FORMAT = "landcover-bundle/1"


@dataclass
class Bundle:
    booster: lgb.Booster
    feature_version: str
    feature_names: list[str]
    class_names: dict[int, str]
    band_layout: list[str]
    invalid_scl: list[int]
    training: dict


def save_bundle(bundle: Bundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": BUNDLE_FORMAT,
        "feature_version": bundle.feature_version,
        "feature_names": bundle.feature_names,
        "class_names": {str(k): v for k, v in bundle.class_names.items()},
        "band_layout": bundle.band_layout,
        "invalid_scl": bundle.invalid_scl,
        "training": bundle.training,
        "model": bundle.booster.model_to_string(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_bundle(path: str | Path) -> Bundle:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path} is not a {BUNDLE_FORMAT} model bundle")
    return Bundle(
        booster=lgb.Booster(model_str=payload["model"]),
        feature_version=payload["feature_version"],
        feature_names=payload["feature_names"],
        class_names={int(k): v for k, v in payload["class_names"].items()},
        band_layout=payload["band_layout"],
        invalid_scl=payload["invalid_scl"],
        training=payload["training"],
    )
