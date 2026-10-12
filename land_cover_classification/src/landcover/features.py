"""Shared feature extraction, used unchanged by the dataset builder and the predictor.

`compute_features` is a pure function from a Scene to a (F, H, W) float32 array whose
layers follow FEATURE_NAMES. Any change to the feature list must bump FEATURE_VERSION.

Neighbourhood features only ever look at valid pixels: masked (cloud, no-data) pixels and
pixels outside the array are excluded from every window, so they never leak into the
statistics of their valid neighbours. Callers that tile an image must pad each tile with
HALO pixels of real context to get the same values as on the whole image.
"""

import numpy as np
from scipy import ndimage

from landcover.imagery import Scene

FEATURE_VERSION = "2-multiscale"

SPECTRAL_NAMES = (
    "b02",
    "b03",
    "b04",
    "b08",
    "ndvi",
    "ndwi",
    "brightness",
    "ratio_b04_b03",
    "ratio_b02_b04",
    "ratio_b03_b02",
)

# Per-pixel layers summarised over square neighbourhoods of each window size.
NEIGHBOURHOOD_LAYERS = ("brightness", "ndvi", "ndwi")
WINDOWS = (3, 7, 15, 31)
NEIGHBOURHOOD_STATS = ("mean", "std", "range")

# Texture: Sobel gradient of brightness, summarised as mean gradient and edge density.
# The gradient itself needs one extra pixel, so these windows stay below the largest one.
EDGE_WINDOWS = (7, 15)
# Gradient magnitude (reflectance per pixel) above which a pixel counts as an edge.
EDGE_THRESHOLD = 0.02

FEATURE_NAMES = (
    SPECTRAL_NAMES
    + tuple(
        f"{layer}_{stat}{w}"
        for layer in NEIGHBOURHOOD_LAYERS
        for w in WINDOWS
        for stat in NEIGHBOURHOOD_STATS
    )
    + ("grad_brightness",)
    + tuple(f"{stat}{w}" for w in EDGE_WINDOWS for stat in ("grad_mean", "edge_density"))
)

# Pixels of context each side needed so a pixel's features match the whole-image values.
HALO = max(max(WINDOWS) // 2, max(EDGE_WINDOWS) // 2 + 1)

# Features are stored and fed to the model at this precision, in training and prediction.
STORAGE_DTYPE = np.float16

_EPS = 1e-6


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan, dtype=np.float32)
    np.divide(num, den, out=out, where=np.abs(den) > _EPS)
    return out


def _window_mean(values: np.ndarray, size: int) -> np.ndarray:
    # Zero padding outside the array; callers divide by the windowed mask to ignore it.
    return ndimage.uniform_filter(values, size=size, mode="constant", cval=0.0)


def _neighbourhood_stats(layer: np.ndarray, size: int) -> dict[str, np.ndarray]:
    """Mean, std and range of the finite pixels in each size x size window."""
    ok = np.isfinite(layer)
    x = np.where(ok, layer, 0.0).astype(np.float64)
    weight = _window_mean(ok.astype(np.float64), size)
    has_data = weight > 0
    safe_weight = np.where(has_data, weight, 1.0)
    mean = _window_mean(x, size) / safe_weight
    var = np.maximum(_window_mean(x * x, size) / safe_weight - mean * mean, 0.0)
    hi = ndimage.maximum_filter(
        np.where(ok, layer, -np.inf), size=size, mode="constant", cval=-np.inf
    )
    lo = ndimage.minimum_filter(
        np.where(ok, layer, np.inf), size=size, mode="constant", cval=np.inf
    )
    stats = {"mean": mean, "std": np.sqrt(var), "range": hi - lo}
    return {k: np.where(has_data, v, np.nan).astype(np.float32) for k, v in stats.items()}


def _gradient_magnitude(layer: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude in units per pixel; NaN unless the full 3x3 is finite."""
    ok = np.isfinite(layer)
    x = np.where(ok, layer, 0.0).astype(np.float32)
    # Each Sobel response is 8x the per-pixel difference across a straight edge.
    gx = ndimage.sobel(x, axis=1, mode="constant") / 8
    gy = ndimage.sobel(x, axis=0, mode="constant") / 8
    full = ndimage.minimum_filter(ok, size=3, mode="constant", cval=False)
    return np.where(full, np.hypot(gx, gy), np.nan).astype(np.float32)


def compute_features(scene: Scene) -> np.ndarray:
    blue, green, red, nir = scene.reflectance
    layers = {
        "b02": blue,
        "b03": green,
        "b04": red,
        "b08": nir,
        "ndvi": _safe_div(nir - red, nir + red),
        "ndwi": _safe_div(green - nir, green + nir),
        "brightness": (blue + green + red + nir) / 4,
        "ratio_b04_b03": _safe_div(red, green),
        "ratio_b02_b04": _safe_div(blue, red),
        "ratio_b03_b02": _safe_div(green, blue),
    }
    for name in NEIGHBOURHOOD_LAYERS:
        for w in WINDOWS:
            for stat, values in _neighbourhood_stats(layers[name], w).items():
                layers[f"{name}_{stat}{w}"] = values

    grad = _gradient_magnitude(layers["brightness"])
    is_edge = np.where(np.isfinite(grad), (grad > EDGE_THRESHOLD).astype(np.float32), np.nan)
    layers["grad_brightness"] = grad
    for w in EDGE_WINDOWS:
        layers[f"grad_mean{w}"] = _neighbourhood_stats(grad, w)["mean"]
        layers[f"edge_density{w}"] = _neighbourhood_stats(is_edge, w)["mean"]

    features = np.stack([layers[name] for name in FEATURE_NAMES]).astype(np.float32)
    features[:, ~scene.valid] = np.nan
    return features


def to_storage(features: np.ndarray) -> np.ndarray:
    """Cast features to STORAGE_DTYPE, clipping to its finite range (NaN is kept)."""
    limit = np.finfo(STORAGE_DTYPE).max
    return np.clip(features, -limit, limit).astype(STORAGE_DTYPE)
