"""Cloud-fill helpers for Sentinel-2 monthly compositing.

Phase 2 provided the cloud-detection foundation: derive a cloud mask from the
SCL band of a stacked GeoTIFF, measure the remaining cloud fraction, and decide
whether a composite is "done" (clear enough to skip the rest of the month).

Phase 3 adds the donor-fill primitives: read a stacked GeoTIFF into an in-memory
band cube, fill still-cloudy base pixels from an acceptable donor (copying the
whole pixel column so bands stay internally consistent), and write the finished
composite back out. The lazy donor loop that drives these lives in the Sentinel-2
processor.
"""

import logging

import numpy as np
import rasterio

logger = logging.getLogger(__name__)

# SCL class 0 is "no data"; never counted as cloud and never an acceptable donor.
SCL_NODATA_CLASS = 0

# Band description used by stack_tile_bands for the scene-classification band.
SCL_BAND_NAME = "SCL"


def read_band_by_name(stacked_path, band_name):
    """Read a single band from a stacked GeoTIFF by its band description.

    stack_tile_bands writes each band's name (e.g. ``"SCL"``) as its band
    description, so we resolve the SCL band by description rather than by a
    fixed index (band order depends on which bands were downloaded).
    """
    target = band_name.upper()
    with rasterio.open(stacked_path) as src:
        for idx, desc in enumerate(src.descriptions, start=1):
            if desc and desc.upper() == target:
                return src.read(idx)
        raise ValueError(
            f"Band '{band_name}' not found in {stacked_path} "
            f"(descriptions: {src.descriptions})"
        )


def cloud_mask_from_scl(scl, cloud_classes):
    """Boolean mask, True where the SCL value is one of the cloud classes."""
    return np.isin(scl, list(cloud_classes))


def compute_cloud_fraction(scl, cloud_classes):
    """Fraction of pixels classified as cloud, over all pixels in the SCL band.

    Returns a value in [0.0, 1.0]. With an empty array, returns 0.0.
    """
    total = scl.size
    if total == 0:
        return 0.0
    cloud = int(np.count_nonzero(cloud_mask_from_scl(scl, cloud_classes)))
    return cloud / total


def composite_is_done(cloud_fraction, done_threshold):
    """A composite is done when its remaining cloud fraction is at or below the
    configured threshold (default 0.0 = strictly zero cloudy pixels)."""
    return cloud_fraction <= done_threshold


def stacked_cloud_fraction(stacked_path, cloud_classes):
    """Convenience: read the SCL band from a stacked GeoTIFF and return its
    cloud fraction for the given cloud classes."""
    scl = read_band_by_name(stacked_path, SCL_BAND_NAME)
    return compute_cloud_fraction(scl, cloud_classes)


def load_stack(stacked_path):
    """Read a stacked GeoTIFF fully into memory for compositing.

    Returns ``(data, descriptions, profile)`` where ``data`` is a
    ``(bands, height, width)`` array, ``descriptions`` is the per-band name
    list (used to locate the SCL band), and ``profile`` is the rasterio
    profile needed to write the composite back out unchanged.
    """
    with rasterio.open(stacked_path) as src:
        data = src.read()
        descriptions = list(src.descriptions)
        profile = src.profile.copy()
    return data, descriptions, profile


def scl_band_index(descriptions):
    """Zero-based index of the SCL band within a stacked cube's band order.

    stack_tile_bands records each band's name as its description, so the SCL
    band is found by description rather than a fixed index (band order depends
    on which bands were downloaded).
    """
    for idx, desc in enumerate(descriptions):
        if desc and desc.upper() == SCL_BAND_NAME:
            return idx
    raise ValueError(f"Band '{SCL_BAND_NAME}' not found (descriptions: {descriptions})")


def donor_acceptable_mask(donor_scl, cloud_classes):
    """Boolean mask, True where a donor pixel may be used to fill a base pixel.

    A donor pixel is acceptable only if it is neither cloud (SCL in the cloud
    set) nor no-data (SCL class 0), so we never replace a cloud with another
    cloud or with a black pixel.
    """
    return ~cloud_mask_from_scl(donor_scl, cloud_classes) & (donor_scl != SCL_NODATA_CLASS)


def apply_donor_fill(base_data, donor_data, scl_index, cloud_classes, filled_mask):
    """Fill still-cloudy, not-yet-filled base pixels from an acceptable donor.

    For every base pixel that is still cloud (its current SCL is in the cloud
    set) **and** has not already been filled, if the donor's pixel at the same
    index is acceptable, the entire pixel column (all bands + SCL) is copied
    from donor to base and that pixel is locked in ``filled_mask``. Non-cloud
    base pixels and already-filled pixels are never touched — the first clear
    observation wins, so results are order-independent for a fixed donor set.

    Both cubes must share the same ``(bands, height, width)`` shape and band
    order (guaranteed for images of the same MGRS tile stacked identically).
    Mutates ``base_data`` and ``filled_mask`` in place; returns the number of
    pixels newly filled by this donor.
    """
    base_scl = base_data[scl_index]
    donor_scl = donor_data[scl_index]

    base_cloud = cloud_mask_from_scl(base_scl, cloud_classes)
    to_fill = base_cloud & ~filled_mask & donor_acceptable_mask(donor_scl, cloud_classes)

    count = int(np.count_nonzero(to_fill))
    if count:
        base_data[:, to_fill] = donor_data[:, to_fill]
        filled_mask |= to_fill
    return count


def write_stack(stacked_path, data, descriptions, profile):
    """Write a composited band cube back to a stacked GeoTIFF, preserving the
    band descriptions so downstream SCL-by-name lookups keep working."""
    with rasterio.open(stacked_path, "w", **profile) as dst:
        dst.write(data)
        for idx, name in enumerate(descriptions, start=1):
            if name:
                dst.set_band_description(idx, name)
