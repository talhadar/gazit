import os
import logging
import threading
import concurrent.futures
import requests
import numpy as np
import rasterio
from pathlib import Path
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
import rasterio
import h5py
import re
import shutil
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import transform as rio_transform
from utils.config import load_config
from utils.data_fetcher import STACDataFetcherFactory
from .sfac import process_sfac_in_blocks, process_sfac_in_blocks_parallel, calibrate_single_image
from pathlib import Path
import json

logger = logging.getLogger(__name__)

NRT_WINDOW_DAYS = 7
UNIT_TO_BYTES = {
	"B":  1,
	"KB": 1024,
	"MB": 1024 ** 2,
	"GB": 1024 ** 3,
	"TB": 1024 ** 4,
}

SFAC_PARAMS_FILENAMES = ["ntl_fix.tif", "mean_ntl.tif", "std_ntl.tif", "a_i_coefficients.tif"]

@dataclass
class StacQuery:
	collection: str
	endpoint: str
	start_date: datetime
	end_date: datetime

def find_h5_url(item):
	for asset in item.assets.values():
		href = getattr(asset, "href", None)
		if href and ".h5" in href.lower():
			return href

	for link in item.links:
		href = getattr(link, "href", None)
		if href and ".h5" in href.lower():
			return href

	return None

def get_stac_queries(start_date: datetime, end_date: datetime, config: dict) -> list[StacQuery]:
	"""
	Returns 1 or 2 StacQuery objects depending on whether the date range
	spans both the standard archive and the NRT window.
	"""
	#now = datetime.now(timezone.utc)
	now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
	nrt_cutoff = now - timedelta(days=NRT_WINDOW_DAYS)

	# Entire range is within NRT window
	if start_date >= nrt_cutoff:
		return [StacQuery(config["collection_nrt"], config["catalog_url_nrt"], start_date, end_date)]

	# Entire range is in standard archive
	if end_date < nrt_cutoff:
		return [StacQuery(config["collection"], config["catalog_url"], start_date, end_date)]

	# Range spans both — split at the NRT cutoff
	return [
		StacQuery(config["collection"], config["catalog_url"], start_date, nrt_cutoff),
		StacQuery(config["collection_nrt"], config["catalog_url_nrt"], nrt_cutoff, end_date),
	]

def _viirs_tile_names_for_bbox(bbox):
	"""Return the set of VIIRS hXXvYY tile names that genuinely overlap the bbox.

	Uses a small epsilon so tiles that only share an edge with the bbox boundary
	(i.e. adjacent tiles) are not included.
	"""
	min_lng, min_lat, max_lng, max_lat = bbox
	eps = 1e-9
	h0 = max(0,  int((min_lng + 180) / 10))
	h1 = min(35, int((max_lng + 180 - eps) / 10))
	v0 = max(0,  int((90 - max_lat) / 10))
	v1 = min(17, int((90 - min_lat - eps) / 10))
	return {f"h{h:02d}v{v:02d}" for h in range(h0, h1 + 1) for v in range(v0, v1 + 1)}


def search_items(bbox, start_date, end_date):
	# Convert string dates from Streamlit widgets
	start_date_str = start_date.strftime("%Y-%m-%d")
	end_date_str = end_date.strftime("%Y-%m-%d")

	config = load_config("config.yaml")
	stac_queries = get_stac_queries(datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc),
								 datetime.strptime(end_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc),
								 config["dnb"])

	stac_items = []

	for stac_query in stac_queries:
		start_date = datetime.strftime(stac_query.start_date, "%Y-%m-%dT00:00:00Z")
		end_date = datetime.strftime(stac_query.end_date, "%Y-%m-%dT23:59:59Z")

		data_fetcher = STACDataFetcherFactory.create(config["dnb"]["catalog_type"], stac_query.endpoint)

		query_stac_items = data_fetcher.fetch_data_with_retry([stac_query.collection], start_date, end_date, config["stac_query_limit"], bbox=bbox)

		stac_items += list(query_stac_items)

	expected_tiles = _viirs_tile_names_for_bbox(bbox)
	filtered = []
	for item in stac_items:
		url = find_h5_url(item)
		if url:
			filename = url.split("/")[-1].split("?")[0]
			parts = filename.split(".")
			tile = parts[2].lower() if len(parts) > 2 else ""
		else:
			tile = item.id.lower()
		if tile in expected_tiles:
			filtered.append(item)
	stac_items = filtered

	return stac_items

def download_file_st(url, filename, progress_bar=None, status_text=None):
	TOKEN = os.getenv("EARTHDATA_TOKEN")
	headers = {"Authorization": f"Bearer {TOKEN}"}    

	if os.path.exists(filename): 
		return filename
	
	with requests.get(url, headers=headers, stream=True, timeout=300) as r:
		r.raise_for_status()
		if "html" in r.headers.get("Content-Type", ""):
			raise RuntimeError("Got HTML - bad token?\n{r.text[:200]}")
		total = int(r.headers.get("Content-Length", 0)) or None
		downloaded = 0
		with open(filename, 'wb') as f:
			for chunk in r.iter_content(chunk_size= 8 << 20):
				if chunk:
					f.write(chunk)
					downloaded += len(chunk)
					if progress_bar and total > 0:
						percent = min(downloaded / total, 1.0)
						progress_bar.progress(percent)
						if status_text:
							status_text.text(f"Downloading: {int(percent*100)}% of {os.path.basename(filename)}")
	return filename

def extract_latlon_from_image(ref_im):
	if ref_im.crs is None:
		raise ValueError("Raster has no CRS")
	x, y = ref_im.transform * (ref_im.width / 2.0, ref_im.height / 2.0)
	lon, lat = rio_transform(ref_im.crs, "EPSG:4326", [x], [y])
	return float(lat[0]), float(lon[0])

def estimate_resolution(ref_im, default_resolution) -> float:
	try:
		rx = abs(float(ref_im.transform.a))
		ry = abs(float(ref_im.transform.e))
		if rx <= 0:
			return default_resolution
		if ry > 0 and abs(rx - ry) > 1e-6:
			return default_resolution
		return float(rx)
	except Exception:
		return default_resolution
	
def build_metadata(tiff_filename, current_frame, previous_frame, formatted_datetime):
	with rasterio.open(tiff_filename) as ref_img:
		lat, lon = extract_latlon_from_image(ref_img)
		height, width = int(ref_img.height), int(ref_img.width)
		resolution = estimate_resolution(ref_img, 500.0)
	
	current_frame = current_frame.replace("_algo", "")
	previous_frame = previous_frame.replace("_algo", "")

	return {
		"BasicData": {
			"sensorId": current_frame,
			"sensorName": "Viirs",
			"sensorType": "PAN_MSI",
			"imageFile": current_frame,
			"imagingTime": formatted_datetime,
			"prevImagingTime": None,
			"nextImagingTime": None,
			"height": width,
			"width": height,
			"resolution": 50000,
			"modeSAR": None,
			"prevFrameId": previous_frame,
			"prevOverlayId": previous_frame
		},
		"CameraData": {
			"focalLengthInPixelsX": 824000.0,
			"focalLengthInPixelsY": 824000.0,
			"fovX": None,
			"fovY": None,
			"cx": int(width // 2),
			"cy": int(height // 2),
			"k1": 0,
			"k2": 0,
			"k3": 0,
			"p1": 0,
			"p2": 0,
			"alpha": None,
			"cameraMake": "NASA",
			"cameraModel": "VIIRS_NIGHT_LIGHTS",
			"focalId": None,
			"exposureDuration": None,
			"fnumber": None
		},
		"CameraPosition": {
			"gpsLatitude": lat,
			"gpsLongitude": lon,
			"gpsAltitude": 824000.0,
			"relativeAltitude": None,
			"losAzimuth": 0.0,
			"losPitch": -90.0,
			"losRoll": 0.0
		},
		"PlatformData": {
			"platformName": "Suomi NPP",
			"PlatformId": "NPP",
			"trueCourse": None,
			"groundSpeed": None,
			"mslAltitude": None,
			"platformYaw": None,
			"platformPitch": None,
			"platformRoll": None
		},
		"Operational": {
			"missionNumber": "",
			"operationUnit": ""
		},
		"SensorSpecificData": {
			"state": 0,
			"sixDofSource": "SAFE_METADATA",
			"groundRef": None
		}
	}

def convert(h5_path: str, output_path: str, dataset: str) -> str:
	"""
	Convert a VNP46A2 HDF5 dataset to a GeoTIFF.

	Parameters
	----------
	h5_path : str
		Path to the .h5 file.

	dataset : str
		Internal HDF5 dataset path.

	output_path : str
		Optional output path.

	Returns
	-------
	str
		Path to generated GeoTIFF.
	"""

	h5_path = Path(h5_path)

	if output_path is None:
		output_path = h5_path.with_suffix(".tif")

	with h5py.File(h5_path, "r") as f:
		# Extract metadata string
		meta = f["HDFEOS INFORMATION/StructMetadata.0"][()].decode()

		ul_x = float(re.search(r"UpperLeftPointMtrs=\(([^,]+),", meta).group(1)) / 1e6
		ul_y = float(re.search(r"UpperLeftPointMtrs=\([^,]+,([^)]+)\)", meta).group(1)) / 1e6
		lr_x = float(re.search(r"LowerRightMtrs=\(([^,]+),", meta).group(1)) / 1e6
		lr_y = float(re.search(r"LowerRightMtrs=\([^,]+,([^)]+)\)", meta).group(1)) / 1e6

		ds = f[dataset]

		data = ds[:]
		fill = ds.attrs["_FillValue"]
		scale = ds.attrs.get("scale_factor", 0.1)

	ntl = np.where(data == fill, np.nan, data.astype(np.float32) * scale)

	height, width = ntl.shape

	transform = from_bounds(
		ul_x,
		lr_y,
		lr_x,
		ul_y,
		width,
		height
	)

	with rasterio.open(
		output_path,
		"w",
		driver="GTiff",
		height=height,
		width=width,
		count=1,
		dtype=np.float32,
		crs=CRS.from_epsg(4326),  # ⚠ See projection note at top of file
		transform=transform,
		nodata=np.nan,
	) as dst:
		dst.write(ntl, 1)

	return str(output_path)

def decode_qf_cloud_mask(qf: np.ndarray):
	qf = qf.astype(np.uint16)

	nodata_mask = (qf == 65535)

	cloud_conf = ((qf >> 6) & 0b11).astype(np.uint8)
	shadow = ((qf >> 8) & 0b1).astype(np.uint8)
	cirrus = ((qf >> 9) & 0b1).astype(np.uint8)
	snow_ice = ((qf >> 10) & 0b1).astype(np.uint8)

	cloud_conf[nodata_mask] = 255
	shadow[nodata_mask] = 255
	cirrus[nodata_mask] = 255
	snow_ice[nodata_mask] = 255

	return cloud_conf, shadow, cirrus, snow_ice

def fabricate_vis_tiff(tiff_input: str) -> str:
    tiff_output = tiff_input.replace("_algo", "")

    if not os.path.exists(tiff_input):
        raise FileNotFoundError(f"Input TIFF does not exist: {tiff_input}")

    with rasterio.open(tiff_input) as src:
        data = src.read(1).astype(np.float64)
        profile = src.profile.copy()

    original_nan = np.isnan(data)
    original_negative = data < 0

    data[original_nan] = 0
    data *= 100

    nodata_mask = original_nan | original_negative
    scaled = np.clip(data, 0, 65535).astype(np.uint16)
    scaled[nodata_mask] = 0

    profile.update(dtype=rasterio.uint16, nodata=0)

    with rasterio.open(tiff_output, 'w', **profile) as dst:
        dst.write(scaled, 1)

    expected_zeros = int(original_nan.sum() + original_negative.sum())
    actual_zeros = int((scaled == 0).sum())

    logger.info(f" -> {tiff_output}")
    logger.info(f"     Expected nodata: {expected_zeros}")
    logger.info(f"     Actual nodata:   {actual_zeros}")

    return tiff_output




def write_tif(path: Path, arr: np.ndarray, transform, crs, nodata=255):
	height, width = arr.shape

	# scale small integer masks so viewers can see them
	arr_vis = arr.copy()

	mask = arr != nodata
	if mask.any():
		max_val = arr[mask].max()
		if max_val <= 3:
			arr_vis[mask] = arr[mask] * 80
		elif max_val == 1:
			arr_vis[mask] = arr[mask] * 255

	with rasterio.open(
		path,
		"w",
		driver="GTiff",
		height=height,
		width=width,
		count=1,
		dtype=arr_vis.dtype,
		crs=crs,
		transform=transform,
		nodata=nodata,
	) as dst:
		dst.write(arr_vis, 1)

def decode_cloud_layers(h5_path: Path, out_dir: Path, dataset: str):
	"""
	Decode the QF_Cloud_Mask dataset and export
	cloud confidence / shadow / cirrus / snow layers.
	"""

	out_dir.mkdir(parents=True, exist_ok=True)

	with h5py.File(h5_path, "r") as f:
		meta = f["HDFEOS INFORMATION/StructMetadata.0"][()].decode()

		ul_x = float(re.search(r"UpperLeftPointMtrs=\(([^,]+),", meta).group(1)) / 1e6
		ul_y = float(re.search(r"UpperLeftPointMtrs=\([^,]+,([^)]+)\)", meta).group(1)) / 1e6
		lr_x = float(re.search(r"LowerRightMtrs=\(([^,]+),", meta).group(1)) / 1e6
		lr_y = float(re.search(r"LowerRightMtrs=\([^,]+,([^)]+)\)", meta).group(1)) / 1e6

		qf = f[dataset][:]

	height, width = qf.shape
	transform = from_bounds(
		ul_x,
		lr_y,
		lr_x,
		ul_y,
		width,
		height
	)
	crs = CRS.from_epsg(4326)

	cloud_conf, shadow, cirrus, snow_ice = decode_qf_cloud_mask(qf)

	outputs = {
		"cloud_confidence": out_dir / f"{h5_path.stem}_cloud_confidence.tif",
		"cloud_shadow": out_dir / f"{h5_path.stem}_shadow.tif",
		"cirrus_flag": out_dir / f"{h5_path.stem}_cirrus.tif",
		"snow_ice_flag": out_dir / f"{h5_path.stem}_snow.tif",
	}

	write_tif(outputs["cloud_confidence"], cloud_conf, transform, crs)
	write_tif(outputs["cloud_shadow"], shadow, transform, crs)
	write_tif(outputs["cirrus_flag"], cirrus, transform, crs)
	write_tif(outputs["snow_ice_flag"], snow_ice, transform, crs)

	return outputs

def _get_folder_size_bytes(folder_path):
	"""Recursively sum the size of all files in a folder."""
	return sum(f.stat().st_size for f in Path(folder_path).rglob("*") if f.is_file())


def _partition_label(partition_index):
	"""Format a partition folder name from its index."""
	return f"part_{partition_index:04d}"

def generate_filenames(image_path):
	# Parse components
	parts = Path(image_path).name.split(".")
	product = parts[0]         # VNP46A2
	date_str = parts[1]        # A2026061
	tile = parts[2]            # h23v05

	# Build current and previous filenames
	if "_NRT" not in product:
		current = f"{product}_NRT.{date_str}.{tile}_algo"
	else:
		current = f"{product}.{date_str}.{tile}_algo"

	year = int(date_str[1:5])
	day = int(date_str[5:])
	prev_day = day - 1
	# Handle year rollover (day 1 → previous year's last day)
	if prev_day == 0:
		year -= 1
		prev_day = 365  # or 366 for leap year
	prev_date_str = f"A{year}{prev_day:03d}"
	if "_NRT" not in product:
		previous = f"{product}_NRT.{prev_date_str}.{tile}_prev"
	else:
		previous = f"{product}.{prev_date_str}.{tile}_prev"

	# Convert Julian date to "yyyy-mm-dd 00:00:00"
	julian_year = int(date_str[1:5])
	julian_day = int(date_str[5:])
	date_formatted = (datetime(julian_year, 1, 1) + timedelta(days=julian_day - 1)).strftime("%Y-%m-%d 00:00:00")

	return current, previous, date_formatted

def extract_parameters_for_tiles(tiles_to_extract_params, config, download_func, on_progress_update=None):
	calibration_year = config["dnb"]["year_for_sfac_tile_calibration"]
	calibration_start_date = datetime(calibration_year, 1, 1)
	calibration_end_date = datetime(calibration_year, 12, 31, 23, 59, 59)
	output_folder = os.path.join(os.getcwd(), config["dnb"]["sfac_params_folder"])

	for tile_name in tiles_to_extract_params.keys():
		bbox = tiles_to_extract_params[tile_name]
		logger.info(f"[DNB] Fetching calibration images for tile {tile_name} (year {calibration_year})...")
		calibration_stac_items = search_items(bbox, calibration_start_date, calibration_end_date)
		logger.info(f"[DNB] Tile {tile_name}: {len(calibration_stac_items)} calibration image(s) found")
		tile_output_folder = os.path.join(output_folder, tile_name)
		tile_images_output_folder = os.path.join(tile_output_folder, "images")

		os.makedirs(tile_images_output_folder, exist_ok=True)

		total = len(calibration_stac_items)
		if on_progress_update:
			on_progress_update("image_complete", 0, total)

		completed = 0
		lock = threading.Lock()

		def process_item(stac_item):
			nonlocal completed
			url = find_h5_url(stac_item)
			base_filename = url.split("/")[-1].split("?")[0]
			output_filename = os.path.join(tile_images_output_folder, base_filename)
			tiff_output_filename = Path(output_filename).with_suffix(".tif")

			if not os.path.exists(tiff_output_filename):
				download_func(url, output_filename)
				convert(output_filename, tiff_output_filename, config["dnb"]["default_dataset"])
				os.remove(output_filename)

			with lock:
				completed += 1
				if on_progress_update:
					on_progress_update("image_complete", completed, total)

		with concurrent.futures.ThreadPoolExecutor(max_workers=config["dnb"]["download_workers"]) as executor:
			futures = [executor.submit(process_item, item) for item in calibration_stac_items]
			for future in concurrent.futures.as_completed(futures):
				future.result()

		logger.info(f"[DNB] Computing SFAC parameters for tile {tile_name}...")
		#process_sfac_in_blocks(tile_images_output_folder, None, export_sfac=False, export_params_dir=tile_output_folder)
		process_sfac_in_blocks_parallel(tile_images_output_folder, None, export_sfac=False, export_params_dir=tile_output_folder, max_workers=config["dnb"]["sfac_process_workers"])
		logger.info(f"[DNB] SFAC parameters saved for tile {tile_name}")
		shutil.rmtree(tile_images_output_folder)

def params_exists(params_folder):			
	for param_filename in SFAC_PARAMS_FILENAMES:
		if os.path.exists(os.path.join(params_folder, param_filename)) == False:
			return False

	if os.path.exists(os.path.join(params_folder, "images")):
		return False
	
	return True

def process_nighttime_data(
	output_path,
	start_date,
	end_date,
	search_bbox,
	partition_size,
	partition_unit,
	download_func,
	on_status_update=None,
	on_progress_update=None
):
	os.makedirs(output_path, exist_ok=True)

	# Validate partition config
	if partition_size is not None:
		partition_unit = partition_unit.upper()
		if partition_unit not in UNIT_TO_BYTES:
			raise ValueError(
				f"Unsupported partition_unit '{partition_unit}'. "
				f"Choose from: {list(UNIT_TO_BYTES)}"
			)
		max_partition_bytes = partition_size * UNIT_TO_BYTES[partition_unit]
	else:
		max_partition_bytes = None

	# Search
	logger.info(f"[DNB] Searching for data ({start_date.date()} → {end_date.date()})...")
	if on_status_update: on_status_update("Searching for data...")
	stac_items = search_items(search_bbox, start_date, end_date)

	if stac_items == []:
		logger.info("[DNB] No items found.")
		return False, "No items found."

	total_items = len(stac_items)
	logger.info(f"[DNB] Found {total_items} item(s)")

	config = load_config("config.yaml")
	
	# ── Download + process all images first (no partitioning yet) ──────────────
	# Partitioning is deferred until after all images are processed so that
	# calibration (SFAC or otherwise) can run across the full dataset.
	processed_folders = []
	tiles_to_extract_params = {}
	tiles_str = ""

	for i in range(total_items):
		url = find_h5_url(stac_items[i])
		tile_name = url.split("/")[-1].split("?")[0].split(".")[2]
		if not params_exists(os.path.join(os.getcwd(), config["dnb"]["sfac_params_folder"], tile_name)) and tile_name not in tiles_to_extract_params.keys():
			tiles_to_extract_params[tile_name] = stac_items[i].bbox
			if tiles_str == "":
				tiles_str = tile_name
			else:
				tiles_str += ", {}".format(tile_name)

	if tiles_to_extract_params:
		logger.info(f"[DNB] Extracting SFAC parameters for tiles: {tiles_str}")
	if on_status_update: on_status_update(f"Extracting parameters for {tiles_str}")

	extract_parameters_for_tiles(tiles_to_extract_params, config, download_func, on_progress_update)

	if on_progress_update:
		on_progress_update("image_complete", 0, total_items)

	completed = 0
	lock = threading.Lock()
	processed_folders = [None] * total_items

	def process_item(i):
		nonlocal completed
		stac_item = stac_items[i]
		url = find_h5_url(stac_item)
		base_filename = url.split("/")[-1].split("?")[0]
		date_str = stac_item.datetime.strftime("%Y-%m-%d")
		year_str = stac_item.datetime.strftime("%Y")
		tile_name = base_filename.split(".")[2]  # e.g. h23v05
		tile_params_folder = os.path.join(os.getcwd(), config["dnb"]["sfac_params_folder"], tile_name)
		item_path = os.path.join(output_path, tile_name, year_str, date_str)
		clouds_path = os.path.join(item_path, "clouds")

		os.makedirs(item_path, exist_ok=True)
		os.makedirs(clouds_path, exist_ok=True)

		image_path = os.path.join(item_path, base_filename)
		current_frame, previous_frame, formatted_datetime = generate_filenames(image_path)
		tiff_output_filename = os.path.join(item_path, current_frame + ".tif")
		metadata_path = os.path.join(item_path, "{}_MD.json".format(current_frame))

		if on_progress_update:
			logger.info(f"[DNB] Downloading {base_filename} ({tile_name}, {date_str})")
			download_func(url, image_path)

		logger.info(f"[DNB] Converting {base_filename} to GeoTIFF...")
		if on_status_update: on_status_update(f"Resampling {base_filename} to GeoTIFF...")

		convert(image_path, tiff_output_filename, config["dnb"]["default_dataset"])
		decode_cloud_layers(Path(image_path), Path(clouds_path), config["dnb"]["clouds_default_dataset"])
		logger.info(f"[DNB] Calibrating {base_filename}...")
		calibrate_single_image(tiff_output_filename, tile_params_folder, tiff_output_filename, block_size=256)


		metadata = build_metadata(tiff_output_filename, current_frame, previous_frame, formatted_datetime)

		with open(metadata_path, "w", encoding="utf-8") as fp:
			json.dump(metadata, fp, indent=4)

		os.remove(image_path)
		processed_folders[i] = item_path

		with lock:
			completed += 1
			if on_progress_update:
				on_progress_update("image_complete", completed, total_items)

	with concurrent.futures.ThreadPoolExecutor(max_workers=config["dnb"]["download_workers"]) as executor:
		futures = [executor.submit(process_item, i) for i in range(total_items)]
		for future in concurrent.futures.as_completed(futures):
			future.result()

	processed_folders = [f for f in processed_folders if f is not None]

	logger.info(f"[DNB] All {total_items} item(s) processed.")
	# ── Partition after all processing is complete ──────────────────────────────
	if max_partition_bytes is not None:
		logger.info("[DNB] Partitioning output folders...")
		if on_status_update: on_status_update("Partitioning output folders...")
		partition_index = 0
		current_partition_bytes = 0

		for folder in processed_folders:
			folder_size = _get_folder_size_bytes(folder)
			if current_partition_bytes + folder_size > max_partition_bytes and current_partition_bytes > 0:
				partition_index += 1
				current_partition_bytes = 0

			partition_path = os.path.join(output_path, _partition_label(partition_index))
			rel = os.path.relpath(folder, output_path)
			dest = os.path.join(partition_path, rel)
			os.makedirs(os.path.dirname(dest), exist_ok=True)
			shutil.move(folder, dest)
			current_partition_bytes += folder_size

	return True, "Processing Download DNB Completed"