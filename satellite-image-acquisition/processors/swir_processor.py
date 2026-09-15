import os
import logging
import requests
import numpy as np
import rasterio
import shutil
from pathlib import Path
from rasterio.transform import from_bounds
from satpy import Scene
from pyresample.geometry import AreaDefinition
from utils.config import load_config
from utils.data_fetcher import STACDataFetcherFactory

logger = logging.getLogger(__name__)

UNIT_TO_BYTES = {
	"B":  1,
	"KB": 1024,
	"MB": 1024 ** 2,
	"GB": 1024 ** 3,
	"TB": 1024 ** 4,
}

def download_file_st(url, filename, progress_bar=None, status_text=None):
	TOKEN = os.getenv("EARTHDATA_TOKEN")
	headers = {"Authorization": f"Bearer {TOKEN}"}    

	if os.path.exists(filename): 
		return filename

	with requests.Session() as s:
		s.headers.update(headers)
		r = s.get(url, stream=True)
		r.raise_for_status()
		
		total_size = int(r.headers.get('content-length', 0))
		downloaded = 0
		
		with open(filename, 'wb') as f:
			for chunk in r.iter_content(chunk_size=1024*1024):
				if chunk:
					f.write(chunk)
					downloaded += len(chunk)
					if progress_bar and total_size > 0:
						percent = min(downloaded / total_size, 1.0)
						progress_bar.progress(percent)
						if status_text:
							status_text.text(f"Downloading: {int(percent*100)}% of {os.path.basename(filename)}")
	return filename

def find_nc_url(stac_item):
	for key in stac_item.assets.keys():
		href = stac_item.assets[key].href
		if href.endswith(".nc") and "s3" not in key:
			return href
	return None

def search_items(bbox, start_date, end_date):
	# Convert string dates from Streamlit widgets
	start_date_str = start_date.strftime("%Y-%m-%d")
	end_date_str = end_date.strftime("%Y-%m-%d")

	config = load_config("config.yaml")
	data_fetcher = STACDataFetcherFactory.create(config["vnp"]["catalog_type"], config["vnp"]["catalog_url"])

	vnp02_items = data_fetcher.fetch_data_with_retry([config["vnp"]["vnp02_collection"]], start_date_str, end_date_str, config["stac_query_limit"], bbox=bbox)
	vnp03_items = data_fetcher.fetch_data_with_retry([config["vnp"]["vnp03_collection"]], start_date_str, end_date_str, config["stac_query_limit"], bbox=bbox)

	paired = []
	for v02 in vnp02_items:
		# Filtering for nighttime
		if v02.datetime.hour >= 21 or v02.datetime.hour <= 3:
			match = next((v03 for v03 in vnp03_items if v03.datetime == v02.datetime), None)
			if match:
				paired.append((v02, match))
	return paired

def _get_folder_size_bytes(folder_path):
	"""Recursively sum the size of all files in a folder."""
	return sum(f.stat().st_size for f in Path(folder_path).rglob("*") if f.is_file())

def _partition_label(partition_index):
	"""Format a partition folder name from its index."""
	return f"part_{partition_index:04d}"

def process_nighttime_data(
	output_path, 
	start_date, 
	end_date, 
	search_bbox,
	partition_size,
	partition_unit,    
	download_func,   # Function to download files
	on_status_update=None, # Callback for text updates
	on_progress_update=None # Callback for progress bars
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
	logger.info(f"[SWIR] Searching for nighttime pairs ({start_date.date()} → {end_date.date()})...")
	if on_status_update: on_status_update("Searching for data...")
	pairs = search_items(search_bbox, start_date, end_date)

	if not pairs:
		logger.info("[SWIR] No nighttime pairs found.")
		return False, "No pairs found."

	total_pairs = len(pairs)
	logger.info(f"[SWIR] Found {total_pairs} nighttime pair(s)")

	if on_progress_update:
		on_progress_update("pair_complete", 0, total_pairs)
	  
	partition_index = 0

	for i, (v02, v03) in enumerate(pairs):
		ts = v02.datetime.strftime("%Y%m%d_%H%M")
		dt = v02.datetime.strftime("%d-%m-%Y")

		# Resolve the base path (with or without partition folder)
		if max_partition_bytes is not None:
			current_partition_path = os.path.join(output_path, _partition_label(partition_index))
			os.makedirs(current_partition_path, exist_ok=True)
			base_path = current_partition_path
		else:
			base_path = output_path

		pair_path = os.path.join(base_path, dt, ts)
		os.makedirs(pair_path, exist_ok=True)
		
		try:
			# 2. Download phase
			url02 = find_nc_url(v02) # Assuming this is a helper you have
			url03 = find_nc_url(v03)
			f02_path = os.path.join(pair_path, url02.split('/')[-1])
			f03_path = os.path.join(pair_path, url03.split('/')[-1])

			if on_progress_update:
				logger.info(f"[SWIR] Downloading pair {i + 1}/{total_pairs}: {ts}")
				download_func(url02, f02_path, "v02")
				download_func(url03, f03_path, "v03")

			bands = ["M07", "M08", "M10", "M11", "M12", "M13", "M14", "M15", "M16"]
			
			# 3. Resample & Convert
			logger.info(f"[SWIR] Resampling pair {ts} to GeoTIFF ({len(bands)} bands)...")
			if on_status_update: on_status_update(f"Resampling {ts} to GeoTIFF...")
			
			width = int((search_bbox[2] - search_bbox[0]) / 0.007)
			height = int((search_bbox[3] - search_bbox[1]) / 0.007)
			
			# Note: You'll need to import or define create_area_def
			area_def = AreaDefinition('custom_grid', 'EPSG:4326', 'custom', 
									  {'proj': 'longlat', 'datum': 'WGS84'},
									  width, height, search_bbox)
						
			scn = Scene(reader="viirs_l1b", filenames=[f02_path, f03_path])
			scn.load(bands)
			local_scn = scn.resample(area_def)
			
			for band in bands:
				output_fn = os.path.join(pair_path, f"Night_{ts}_{band}.tif")
				data = local_scn[band].values
				area = local_scn[band].attrs['area']
				
				west, south, east, north = area.area_extent
				transform = from_bounds(west, south, east, north, area.width, area.height)

				with rasterio.open(
					output_fn, "w", driver="GTiff",
					height=area.height, width=area.width,
					count=1, dtype=np.float32, crs=area.crs,
					transform=transform, nodata=np.nan,
				) as dst:
					dst.write(data.astype(np.float32), 1)
			
			# Cleanup
			os.remove(f02_path)
			os.remove(f03_path)
				
			# Check partition size and roll over if needed
			if max_partition_bytes is not None:
				current_partition_size = _get_folder_size_bytes(current_partition_path)
				if current_partition_size > max_partition_bytes:
					logger.info(f"[SWIR] Partition {partition_index} full — rolling over to next partition")
					partition_index += 1
					new_partition_path = os.path.join(output_path, _partition_label(partition_index))
					new_pair_path = os.path.join(new_partition_path, dt, ts)
					os.makedirs(os.path.dirname(new_pair_path), exist_ok=True)
					shutil.move(pair_path, new_pair_path)
							
			if on_progress_update:
				on_progress_update("pair_complete", i + 1, total_pairs)

		except Exception as e:
			logger.error(f"[SWIR] Error processing pair {ts}: {e}")
			if on_status_update: on_status_update(f"Error processing {ts}: {e}")
			continue

	logger.info(f"[SWIR] All {total_pairs} pair(s) processed.")
	return True, "Processing Download SWIR Completed"