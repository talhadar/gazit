import os
import re
import glob
import logging
import warnings
import concurrent.futures
from datetime import datetime, timedelta
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import uniform_filter

logger = logging.getLogger(__name__)

# Anchor date for absolute day index calculation (cross-year safe)
ANCHOR_DATE = datetime(2022, 1, 1)


# =====================================================================
# Mathematical Helper Functions
# =====================================================================

def nan_aware_spatial_filter_2d(data):
    """
    Applies a 3x3 uniform spatial filter on a single 2D array, ignoring NaN values.
    Used by calibrate_single_image for processing a single day.
    """
    valid_mask = ~np.isnan(data)
    data_zeroed = np.where(valid_mask, data, 0.0)

    mean_data = uniform_filter(data_zeroed, size=3, mode='reflect')
    valid_counts = uniform_filter(valid_mask.astype(float), size=3, mode='reflect')

    with np.errstate(divide='ignore', invalid='ignore'):
        result = mean_data / valid_counts

    return np.where(valid_counts == 0, np.nan, result)

def nan_aware_spatial_filter(data):
    """
    Applies a 3x3 uniform spatial filter that ignores NaN values.
    Instead of a single NaN ruining the entire 3x3 window, the mean
    is calculated only from the valid pixels in that window.
    """
    valid_mask = ~np.isnan(data)
    data_zeroed = np.where(valid_mask, data, 0.0)

    # Calculate basic moving average
    mean_data = uniform_filter(data_zeroed, size=(1, 3, 3), mode='reflect')
    # Count how many valid (non-NaN) pixels were actually in each window
    valid_counts = uniform_filter(valid_mask.astype(float), size=(1, 3, 3), mode='reflect')

    with np.errstate(divide='ignore', invalid='ignore'):
        result = mean_data / valid_counts

    # If the entire window consisted of NaNs, keep the result as NaN
    return np.where(valid_counts == 0, np.nan, result)


def apply_sfac(ntl_data, days_array, return_params=False, return_sfac=True):
    """
    Applies the SFAC algorithm on a 3D block of NTL data,
    safely handling and ignoring NaN values across time and space.
    Optionally returns calibration parameters alongside or instead of the main result.
    """
    days, rows, cols = ntl_data.shape

    # Using python's warnings module to suppress 'All-NaN slice' warnings
    # which happen when a pixel is NaN for the entire year (e.g., ocean or no-data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # -----------------------------------------------------------------
        # STEP 1: Identify Extreme Events (Outliers)
        # -----------------------------------------------------------------
        mean_ntl = np.nanmean(ntl_data, axis=0)
        std_ntl = np.nanstd(ntl_data, axis=0)

        # Extreme events: > 3 standard deviations from the mean
        is_outlier = ntl_data > (mean_ntl + 3 * std_ntl)

        # -----------------------------------------------------------------
        # STEP 2: A-average Filtering for Mismatch Error Correction
        # -----------------------------------------------------------------
        ntl_no_outliers = np.where(is_outlier, np.nan, ntl_data)

        # Calculate 5th percentile
        p05 = np.nanpercentile(ntl_no_outliers, 5, axis=0)

        bottom_5_mask = ntl_no_outliers <= p05

        # Calculate the fixed base light intensity
        ntl_fix = np.nanmean(np.where(bottom_5_mask, ntl_no_outliers, np.nan), axis=0)

        # Isolate the spatial mismatch component
        mismatch_component = ntl_data - ntl_fix

        # Apply the smart 3x3 spatial filter that ignores NaNs
        filtered_mismatch = nan_aware_spatial_filter(mismatch_component)

        ntl_filtered = ntl_fix + filtered_mismatch

        # Restore the original values for days with extreme events
        ntl_filtered = np.where(is_outlier, ntl_data, ntl_filtered)

        # -----------------------------------------------------------------
        # STEP 3: Angular Effect Correction (16-day cycle)
        # -----------------------------------------------------------------
        ntl_filtered_no_outliers = np.where(is_outlier, np.nan, ntl_filtered)

        ntl_annual_mean = np.nanmean(ntl_filtered_no_outliers, axis=0)

        group_means = np.zeros((16, rows, cols))
        
        if return_sfac:
            ntl_sfac = np.zeros_like(ntl_filtered)
            
        if return_params:
            a_i_groups = np.ones((16, rows, cols))

        vza_groups = days_array % 16

        for i in range(16):
            group_indices = (vza_groups == i)

            if not np.any(group_indices):
                continue

            group_days = ntl_filtered_no_outliers[group_indices, :, :]

            group_means[i] = np.nanmean(group_days, axis=0)

            # Calculate angular coefficient (A_i)
            with np.errstate(divide='ignore', invalid='ignore'):
                a_i = np.where(ntl_annual_mean != 0, group_means[i] / ntl_annual_mean, 1.0)
                a_i = np.where(np.isnan(a_i), 1.0, a_i)
                # Prevent division by zero if the angle group was completely dark
                a_i = np.where(a_i == 0, 1.0, a_i)

            if return_params:
                a_i_groups[i] = a_i

            if return_sfac:
                # Apply the correction factor to all days in this VZA group
                ntl_sfac[group_indices, :, :] = ntl_filtered[group_indices, :, :] / a_i

        # Ensure pixels that were originally NaN (e.g., water/clouds) remain NaN
        if return_sfac:
            original_nan_mask = np.isnan(ntl_data)
            ntl_sfac = np.where(original_nan_mask, np.nan, ntl_sfac)

        results = {}
        if return_sfac:
            results['sfac'] = ntl_sfac
        if return_params:
            results['ntl_fix'] = ntl_fix
            results['a_i'] = a_i_groups
            results['mean_ntl'] = mean_ntl
            results['std_ntl'] = std_ntl
            
        return results


# =====================================================================
# File Management & Memory-Efficient Processing (Block-by-Block)
# =====================================================================

def extract_absolute_day(filename):
    """
    Extracts an absolute day index from a VIIRS filename by computing
    the number of days elapsed since ANCHOR_DATE.

    Expected filename segment: 'A<YYYY><DOY>' (e.g. 'A2022045').
    Returns an integer delta_days, or raises IndexError/ValueError on
    filenames that do not match the expected naming convention.
    """
    parts = filename.split('.')
    date_part = [p for p in parts if p.startswith(('A', 'a'))][0]  # raises IndexError if missing
    year = int(date_part[1:5])
    doy  = int(date_part[5:8])
    file_date = datetime(year, 1, 1) + timedelta(days=doy - 1)
    delta_days = (file_date - ANCHOR_DATE).days
    return delta_days


def extract_tile_from_filename(filename):
    """
    Extracts the MODIS-sinusoidal tile identifier (e.g. 'h23v05') from a
    VIIRS filename.  Returns None if the pattern is not found.
    """
    match = re.search(r'(h\d{2}v\d{2})', os.path.basename(filename), re.IGNORECASE)
    return match.group(1).lower() if match else None


def validate_single_tile(file_list):
    """
    Ensures every file in *file_list* belongs to exactly one MODIS tile.
    Returns the tile string (e.g. 'h23v05').
    Raises ValueError if zero or more than one tile is detected.
    """
    tiles = set()
    for f in file_list:
        tile = extract_tile_from_filename(f)
        if tile is not None:
            tiles.add(tile)
    if len(tiles) == 0:
        raise ValueError("Could not determine tile from any filename in the list.")
    if len(tiles) > 1:
        raise ValueError(
            f"FATAL: Multiple tiles detected in a single calibration run: "
            f"{sorted(tiles)}.  This would produce corrupted calibration.  "
            f"Separate the files into per-tile directories first."
        )
    return tiles.pop()

def process_sfac_in_blocks(input_folder, output_folder=None, block_size=256, file_extension="*.tif", 
                           export_sfac=True, export_params_dir=None):
    """
    Processes the NTL data in spatial blocks to prevent memory crashes,
    and optionally saves the corrected SFAC results and/or internal calibration parameters.
    """
    if not export_sfac and export_params_dir is None:
        raise ValueError("Both export_sfac and export_params_dir are disabled. Nothing to export.")
    
    if export_sfac and not output_folder:
        raise ValueError("output_folder must be provided if export_sfac is True.")

    if export_sfac:
        os.makedirs(output_folder, exist_ok=True)
    if export_params_dir:
        os.makedirs(export_params_dir, exist_ok=True)

    search_pattern = os.path.join(input_folder, file_extension)
    file_list = sorted(glob.glob(search_pattern))

    # Filter out already-calibrated SFAC_ files (safe when output_folder == input_folder)
    file_list = [f for f in file_list if not os.path.basename(f).startswith("SFAC_")]

    if not file_list:
        raise ValueError("No matching (non-SFAC) files found in the input folder.")

    # Validate that all files belong to the same tile
    tile = validate_single_tile(file_list)
    logger.info(f"Validated: all {len(file_list)} files belong to tile '{tile}'.")

    days_list = []
    # Extract an absolute day index (days since ANCHOR_DATE) from each filename
    for file_path in file_list:
        filename = os.path.basename(file_path)
        try:
            days_list.append(extract_absolute_day(filename))
        except (IndexError, ValueError):
            continue

    days_array = np.array(days_list)
    num_days = len(days_array)

    # Open the first file to read metadata (dimensions, CRS, etc.)
    with rasterio.open(file_list[0]) as src0:
        meta = src0.meta.copy()
        height = src0.height
        width = src0.width

    logger.info(f"Starting to process {num_days} days. Total map dimensions: {width}x{height}")

    # Open all input files for reading and create all output files for writing
    src_files = [rasterio.open(f) for f in file_list]

    dst_files = []
    if export_sfac:
        for f in file_list:
            out_name = "SFAC_" + os.path.basename(f)
            out_path = os.path.join(output_folder, out_name)

            # Update metadata to save as Float32 and explicitly support NaN
            sfac_meta = meta.copy()
            sfac_meta.update(dtype=rasterio.float32, nodata=np.nan)
            dst_files.append(rasterio.open(out_path, 'w', **sfac_meta))

    dst_param_files = {}
    if export_params_dir:
        single_band_meta = meta.copy()
        single_band_meta.update(count=1, dtype=rasterio.float32, nodata=np.nan)

        ntl_fix_path = os.path.join(export_params_dir, "ntl_fix.tif")
        dst_param_files['ntl_fix'] = rasterio.open(ntl_fix_path, 'w', **single_band_meta)

        mean_ntl_path = os.path.join(export_params_dir, "mean_ntl.tif")
        dst_param_files['mean_ntl'] = rasterio.open(mean_ntl_path, 'w', **single_band_meta)

        std_ntl_path = os.path.join(export_params_dir, "std_ntl.tif")
        dst_param_files['std_ntl'] = rasterio.open(std_ntl_path, 'w', **single_band_meta)

        a_i_path = os.path.join(export_params_dir, "a_i_coefficients.tif")
        a_i_meta = meta.copy()
        a_i_meta.update(count=16, dtype=rasterio.float32, nodata=np.nan)
        dst_param_files['a_i'] = rasterio.open(a_i_path, 'w', **a_i_meta)

    export_params_bool = export_params_dir is not None

    try:
        # Loop through the map in blocks (windows)
        for row_off in range(0, height, block_size):
            for col_off in range(0, width, block_size):

                window_height = min(block_size, height - row_off)
                window_width = min(block_size, width - col_off)
                window = Window(col_off, row_off, window_width, window_height)

                logger.info(f"Processing block at: col={col_off}, row={row_off}...")

                # Load the current block across all days into a small 3D array
                block_data = np.zeros((num_days, window_height, window_width), dtype=np.float32)
                for t in range(num_days):
                    data_read = src_files[t].read(1, window=window)
                    nodata_val = src_files[t].nodata

                    # Convert nodata values (if present) to np.nan
                    if nodata_val is not None:
                        data_read = np.where(data_read == nodata_val, np.nan, data_read)
                    block_data[t, :, :] = data_read

                # Apply the main SFAC algorithm on the block
                results = apply_sfac(
                    block_data, 
                    days_array, 
                    return_params=export_params_bool, 
                    return_sfac=export_sfac
                )

                # Write the corrected results back to the output files
                if export_sfac:
                    corrected_block = results['sfac']
                    for t in range(num_days):
                        dst_files[t].write(corrected_block[t, :, :].astype(rasterio.float32), 1, window=window)
                
                if export_params_bool:
                    dst_param_files['ntl_fix'].write(results['ntl_fix'].astype(rasterio.float32), 1, window=window)
                    dst_param_files['mean_ntl'].write(results['mean_ntl'].astype(rasterio.float32), 1, window=window)
                    dst_param_files['std_ntl'].write(results['std_ntl'].astype(rasterio.float32), 1, window=window)
                    a_i_block = results['a_i']
                    for b in range(16):
                        dst_param_files['a_i'].write(a_i_block[b].astype(rasterio.float32), b + 1, window=window)

    finally:
        # Safely close all files to release memory
        for src in src_files:
            src.close()
        for dst in dst_files:
            dst.close()
        for dst_param in dst_param_files.values():
            dst_param.close()

    logger.info("Process completed successfully!")


def process_sfac_in_blocks_parallel(input_folder, output_folder=None, block_size=256, file_extension="*.tif",
                                    export_sfac=True, export_params_dir=None, max_workers=4):
    """
    Parallel version of process_sfac_in_blocks. Each block's read + SFAC computation
    runs in a thread pool; writes back to the output files are serialized in the main thread.
    """
    if not export_sfac and export_params_dir is None:
        raise ValueError("Both export_sfac and export_params_dir are disabled. Nothing to export.")

    if export_sfac and not output_folder:
        raise ValueError("output_folder must be provided if export_sfac is True.")

    if export_sfac:
        os.makedirs(output_folder, exist_ok=True)
    if export_params_dir:
        os.makedirs(export_params_dir, exist_ok=True)

    search_pattern = os.path.join(input_folder, file_extension)
    file_list = sorted(glob.glob(search_pattern))
    file_list = [f for f in file_list if not os.path.basename(f).startswith("SFAC_")]

    if not file_list:
        raise ValueError("No matching (non-SFAC) files found in the input folder.")

    tile = validate_single_tile(file_list)
    logger.info(f"Validated: all {len(file_list)} files belong to tile '{tile}'.")

    days_list = []
    for file_path in file_list:
        filename = os.path.basename(file_path)
        try:
            days_list.append(extract_absolute_day(filename))
        except (IndexError, ValueError):
            continue

    days_array = np.array(days_list)
    num_days = len(days_array)

    with rasterio.open(file_list[0]) as src0:
        meta = src0.meta.copy()
        height = src0.height
        width = src0.width

    logger.info(f"Starting to process {num_days} days. Total map dimensions: {width}x{height}")

    dst_files = []
    if export_sfac:
        sfac_meta = meta.copy()
        sfac_meta.update(dtype=rasterio.float32, nodata=np.nan)
        for f in file_list:
            out_path = os.path.join(output_folder, "SFAC_" + os.path.basename(f))
            dst_files.append(rasterio.open(out_path, 'w', **sfac_meta))

    dst_param_files = {}
    if export_params_dir:
        single_band_meta = meta.copy()
        single_band_meta.update(count=1, dtype=rasterio.float32, nodata=np.nan)
        dst_param_files['ntl_fix'] = rasterio.open(os.path.join(export_params_dir, "ntl_fix.tif"), 'w', **single_band_meta)
        dst_param_files['mean_ntl'] = rasterio.open(os.path.join(export_params_dir, "mean_ntl.tif"), 'w', **single_band_meta)
        dst_param_files['std_ntl'] = rasterio.open(os.path.join(export_params_dir, "std_ntl.tif"), 'w', **single_band_meta)
        a_i_meta = meta.copy()
        a_i_meta.update(count=16, dtype=rasterio.float32, nodata=np.nan)
        dst_param_files['a_i'] = rasterio.open(os.path.join(export_params_dir, "a_i_coefficients.tif"), 'w', **a_i_meta)

    export_params_bool = export_params_dir is not None

    blocks = [
        (row_off, col_off)
        for row_off in range(0, height, block_size)
        for col_off in range(0, width, block_size)
    ]

    def compute_block(row_off, col_off):
        window_height = min(block_size, height - row_off)
        window_width = min(block_size, width - col_off)
        window = Window(col_off, row_off, window_width, window_height)

        local_src_files = [rasterio.open(f) for f in file_list]
        try:
            block_data = np.zeros((num_days, window_height, window_width), dtype=np.float32)
            for t in range(num_days):
                data_read = local_src_files[t].read(1, window=window)
                nodata_val = local_src_files[t].nodata
                if nodata_val is not None:
                    data_read = np.where(data_read == nodata_val, np.nan, data_read)
                block_data[t, :, :] = data_read
        finally:
            for src in local_src_files:
                src.close()

        results = apply_sfac(block_data, days_array, return_params=export_params_bool, return_sfac=export_sfac)
        return window, results

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_block = {
                executor.submit(compute_block, row_off, col_off): (row_off, col_off)
                for row_off, col_off in blocks
            }

            for future in concurrent.futures.as_completed(future_to_block):
                row_off, col_off = future_to_block[future]
                logger.info(f"Writing block at: col={col_off}, row={row_off}...")
                window, results = future.result()

                if export_sfac:
                    corrected_block = results['sfac']
                    for t in range(num_days):
                        dst_files[t].write(corrected_block[t, :, :].astype(rasterio.float32), 1, window=window)

                if export_params_bool:
                    dst_param_files['ntl_fix'].write(results['ntl_fix'].astype(rasterio.float32), 1, window=window)
                    dst_param_files['mean_ntl'].write(results['mean_ntl'].astype(rasterio.float32), 1, window=window)
                    dst_param_files['std_ntl'].write(results['std_ntl'].astype(rasterio.float32), 1, window=window)
                    a_i_block = results['a_i']
                    for b in range(16):
                        dst_param_files['a_i'].write(a_i_block[b].astype(rasterio.float32), b + 1, window=window)
    finally:
        for dst in dst_files:
            dst.close()
        for dst_param in dst_param_files.values():
            dst_param.close()

    logger.info("Process completed successfully!")


# =====================================================================
# Single-Image Calibration Using Pre-Computed Parameters
# =====================================================================

def calibrate_single_image(image_path, params_dir, output_path, block_size=256):
    """
    Calibrates a single raw NTL image using pre-computed SFAC parameters.

    Requires the following parameter files in params_dir:
        - ntl_fix.tif        : Fixed base light intensity (1 band)
        - a_i_coefficients.tif : Angular correction coefficients (16 bands)
        - mean_ntl.tif       : Yearly mean radiance (1 band)
        - std_ntl.tif        : Yearly standard deviation (1 band)

    The absolute day index is extracted from the image filename to determine
    which of the 16 angular groups (day % 16) to apply.
    """
    # Extract the day index from the filename
    filename = os.path.basename(image_path)
    abs_day = extract_absolute_day(filename)
    group_index = abs_day % 16  # 0-based band index

    # Open the parameter files
    ntl_fix_path = os.path.join(params_dir, "ntl_fix.tif")
    a_i_path = os.path.join(params_dir, "a_i_coefficients.tif")
    mean_path = os.path.join(params_dir, "mean_ntl.tif")
    std_path = os.path.join(params_dir, "std_ntl.tif")

    src_img = rasterio.open(image_path)
    src_fix = rasterio.open(ntl_fix_path)
    src_ai = rasterio.open(a_i_path)
    src_mean = rasterio.open(mean_path)
    src_std = rasterio.open(std_path)

    meta = src_img.meta.copy()
    meta.update(dtype=rasterio.float32, nodata=np.nan)
    height, width = src_img.height, src_img.width

    # On Windows, GDAL cannot delete an open file. Writing to the same path as
    # the input causes a "Permission denied" failure and a corrupt output TIFF.
    # Write to a sibling .tmp file and atomically replace after all handles close.
    in_place = os.path.normpath(str(image_path)) == os.path.normpath(str(output_path))
    write_path = str(output_path) + ".tmp" if in_place else output_path

    dst = rasterio.open(write_path, 'w', **meta)

    logger.info(f"Calibrating '{filename}' (absolute day={abs_day}, group={group_index})")

    try:
        for row_off in range(0, height, block_size):
            for col_off in range(0, width, block_size):
                win_h = min(block_size, height - row_off)
                win_w = min(block_size, width - col_off)
                window = Window(col_off, row_off, win_w, win_h)

                # Read the raw image block
                raw = src_img.read(1, window=window).astype(np.float32)
                nodata_val = src_img.nodata
                if nodata_val is not None:
                    raw = np.where(raw == nodata_val, np.nan, raw)

                # Read pre-computed parameter blocks
                ntl_fix = src_fix.read(1, window=window).astype(np.float32)
                a_i = src_ai.read(group_index + 1, window=window).astype(np.float32)  # 1-indexed band
                mean_ntl = src_mean.read(1, window=window).astype(np.float32)
                std_ntl = src_std.read(1, window=window).astype(np.float32)

                # --- Replicate the SFAC pipeline for a single day ---

                # Step 1: Outlier detection
                is_outlier = raw > (mean_ntl + 3 * std_ntl)

                # Step 2: Mismatch correction with spatial filtering
                mismatch = raw - ntl_fix
                filtered_mismatch = nan_aware_spatial_filter_2d(mismatch)
                ntl_filtered = ntl_fix + filtered_mismatch

                # Restore original values for outlier pixels (skip spatial smoothing)
                ntl_filtered = np.where(is_outlier, raw, ntl_filtered)

                # Step 3: Angular correction
                with np.errstate(divide='ignore', invalid='ignore'):
                    calibrated = ntl_filtered / a_i

                # Preserve original NaN mask
                calibrated = np.where(np.isnan(raw), np.nan, calibrated)

                dst.write(calibrated.astype(rasterio.float32), 1, window=window)
    finally:
        src_img.close()
        src_fix.close()
        src_ai.close()
        src_mean.close()
        src_std.close()
        dst.close()

    if in_place:
        os.replace(write_path, output_path)
        from processors.dnb_processor import fabricate_vis_tiff
        fabricate_vis_tiff(output_path)

    logger.info(f"Calibrated image saved to: {output_path}")


# =====================================================================
# Execution
# =====================================================================
if __name__ == "__main__":
    # Define your local directories
    input_dir = "./data/h21v05/tif_projected"
    output_dir = "./data/h21v05/sfac_corrected_data"
    params_dir = "./data/sfac_calibration_params_h21v05"
    single_img_path = "./data/tif_projected/VNP46A2.A2026088.h23v05.002.2026089051226.tif"
    single_output_path = "./data/sfac_corrected_data_22.26/SFAC_VNP46A2.A2026088.h23v05.002.2026089051226.tif"

    process_sfac_in_blocks(input_dir, output_folder=output_dir, export_sfac=True, export_params_dir=params_dir, block_size=256)