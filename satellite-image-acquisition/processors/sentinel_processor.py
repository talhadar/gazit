import os
import logging
import shutil
import tempfile
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.config import load_config
from utils.data_fetcher import STACDataFetcherFactory
from utils.s3_connector import S3ConnectorFactory
from utils.image_converter import convert_image
from utils.stack_bands import stack_tile_bands
from utils.cloud_fill import (
	stacked_cloud_fraction,
	composite_is_done,
	compute_cloud_fraction,
	load_stack,
	scl_band_index,
	apply_donor_fill,
	write_stack,
)
import numpy as np

logger = logging.getLogger(__name__)

UNIT_TO_BYTES = {
	"B":  1,
	"KB": 1024,
	"MB": 1024 ** 2,
	"GB": 1024 ** 3,
	"TB": 1024 ** 4,
}
		
def download_file_st(config, stac_item, output_path, progress_bar=None, status_text=None):
	s3_connector = S3ConnectorFactory.create(config["sentinel"])
	bands = config["sentinel"].get("bands") or list(stac_item.assets.keys())

	current_finished = 0

	for band in bands:
		try:
			url = stac_item.assets[band].href
			if url.endswith("value"):
				continue
			
			s3_connector.download_files(config["sentinel"]["bucket_name"], url, output_path)
			current_finished += 1
			if progress_bar:
				percent = min(current_finished / len(bands), 1.0)
				progress_bar.progress(percent)
				if status_text:
					status_text.text(f"Downloading: {int(percent*100)}% of {os.path.basename(stac_item.id)}")
		except Exception as exp:
			raise exp
		
def get_downloaded_filenames(image_ouptut_folder):
	return list(Path(image_ouptut_folder).rglob("*.jp2"))

def search_items(bbox, start_date, end_date, max_cloud_cover, mgrs_tile=None):
	# Convert string dates from Streamlit widgets
	start_date_str = start_date.strftime("%Y-%m-%d")
	end_date_str = end_date.strftime("%Y-%m-%d")
	filters = None

	if max_cloud_cover is not None:
		filters = [{"name": "CloudCover", "op": "<", "property": "eo:cloud_cover", "value": max_cloud_cover}]

	config = load_config("config.yaml")
	data_fetcher = STACDataFetcherFactory.create(config["sentinel"]["catalog_type"], config["sentinel"]["catalog_url"])
	stac_items = list(data_fetcher.fetch_data_with_retry(config["sentinel"]["collections"], start_date_str, end_date_str, config["stac_query_limit"], filters, bbox=bbox))

	if mgrs_tile:
		# grid:code is "T33TWK" or "MGRS-33TWK"; item.id is "S2A_McleSIL2A_..._T33TWK_..."
		# checking both covers catalogs that use either convention
		stac_items = [
			item for item in stac_items
			if mgrs_tile in item.properties.get("grid:code", "") or mgrs_tile in item.id
		]

	return stac_items

def _filter_earliest_per_tile_orbit(stac_items):
	"""Keep only the earliest item per (grid:code, relative_orbit) combination."""
	earliest_by_tile_orbit = {}

	for item in stac_items:
		tile_orbit = "{}-{}".format(item.properties["grid:code"], item.properties["sat:relative_orbit"])
		existing = earliest_by_tile_orbit.get(tile_orbit)
		if existing is None or item.datetime < existing.datetime:
			earliest_by_tile_orbit[tile_orbit] = item

	return list(earliest_by_tile_orbit.values())

def _group_items_by_tile(stac_items):
	"""Group monthly cloud-fill candidates into per-tile composite work units.

	Pools all relative orbits of a tile (grouping key is ``grid:code`` only)
	and orders each tile's images chronologically, ties broken by lowest image
	id, so the ordering is deterministic. Returns a list of ``(base, donors)``
	tuples: ``base`` is the earliest image (the composite anchor) and ``donors``
	is the chronological list of the remaining same-month images used to fill
	the base's cloudy pixels.

	Note: this groups by ``grid:code`` alone, so a bounding box that spans
	multiple MGRS tiles naturally produces one independent work unit — and
	therefore one independent composite — per tile. Nothing here assumes a
	single tile.
	"""
	by_tile = {}
	for item in stac_items:
		tile = item.properties.get("grid:code", "")
		by_tile.setdefault(tile, []).append(item)

	work_units = []
	for tile, items in by_tile.items():
		ordered = sorted(items, key=lambda it: (it.datetime, it.id))
		work_units.append((ordered[0], ordered[1:]))
	return work_units


def _get_folder_size_bytes(folder_path):
	"""Recursively sum the size of all files in a folder."""
	return sum(f.stat().st_size for f in Path(folder_path).rglob("*") if f.is_file())


def _partition_label(partition_index):
	"""Format a partition folder name from its index."""
	return f"part_{partition_index:04d}"


def _upload_item_to_s3(connector, bucket, item_dir, s3_prefix):
	"""Upload all files in item_dir to S3 under s3_prefix. Returns True if all succeed."""
	all_ok = True
	for root, _, files in os.walk(item_dir):
		for filename in files:
			file_path = os.path.join(root, filename)
			relative = os.path.relpath(file_path, item_dir)
			object_key = f"{s3_prefix}/{relative}".replace("\\", "/")
			try:
				ok = connector.upload_file(bucket, file_path, object_key, verbose=False)
				if not ok:
					all_ok = False
			except Exception as e:
				logger.error(f"[Sentinel] Upload error for {file_path}: {e}")
				all_ok = False
	return all_ok


def _fill_from_donors(
	config,
	download_func,
	base_item,
	donor_items,
	current_output_path,
	stacked_path,
	cloud_classes,
	done_threshold,
	cloud_fraction,
	on_status_update=None,
	s3_mode=False,
):
	"""Lazily fill a base composite's cloudy pixels from later same-month images.

	The base stack at ``stacked_path`` is loaded once into memory. Donors (the
	tile's remaining chronological images) are downloaded and stacked one at a
	time, and only while cloudy pixels remain: after each donor the remaining
	cloud fraction is recomputed, and the loop stops as soon as it reaches the
	done threshold or the donors are exhausted. Each donor's raw band files are
	removed as soon as it has contributed. If any pixels were filled, the
	composited cube is written back over ``stacked_path``. Returns the final
	remaining cloud fraction.

	In local (non-S3) output mode, before the donor loop mutates the base cube
	an in-memory snapshot of it is kept; if any pixels are ultimately filled, the
	snapshot is written to a sibling ``<basename>_original.tif`` so the pre-fill
	base can be compared against the filled composite. In S3 mode no original is
	written. The snapshot reuses the base's band descriptions and rasterio
	profile, so the original is band-for-band and pixel-for-pixel comparable to
	the filled composite.

	This entire function operates only on the given (per-item) directory and
	the base_item/donor_items passed to it, so it is safe to call from multiple
	worker threads concurrently on different items.
	"""
	tile = base_item.properties.get("grid:code", base_item.id)
	target_resolution = config["sentinel"]["target_resolution"]

	base_data, descriptions, profile = load_stack(stacked_path)
	scl_index = scl_band_index(descriptions)
	filled_mask = np.zeros(base_data.shape[1:], dtype=bool)
	total_filled = 0

	# Snapshot the pre-fill base cube before the donor loop mutates it in place.
	# In S3 mode nothing extra is written, so the snapshot is skipped entirely.
	original_snapshot = None if s3_mode else base_data.copy()

	for donor_item in donor_items:
		if composite_is_done(cloud_fraction, done_threshold):
			break

		donor_dir = os.path.join(current_output_path, f"donor_{donor_item.id}")
		os.makedirs(donor_dir, exist_ok=True)
		try:
			if on_status_update:
				on_status_update(f"[Sentinel] {tile} filling from donor {donor_item.id}...")
			logger.debug(f"[Sentinel] {tile} downloading donor {donor_item.id}")
			if download_func:
				download_func(config, donor_item, donor_dir)

			donor_stack_name = f"{donor_item.id}.tif"
			stack_tile_bands(donor_dir, target_resolution, donor_dir, donor_stack_name)
			donor_data, _donor_desc, _donor_profile = load_stack(os.path.join(donor_dir, donor_stack_name))

			# Same-tile images should share the base's pixel grid; a donor whose
			# raster dimensions differ (e.g. an unexpected partial granule) is
			# skipped with a warning so it cannot corrupt the composite via a
			# misaligned index-for-index fill.
			if donor_data.shape != base_data.shape:
				logger.warning(
					f"[Sentinel] {tile} donor {donor_item.id} skipped — raster dimensions "
					f"{donor_data.shape} do not match base {base_data.shape}"
				)
				continue

			filled = apply_donor_fill(base_data, donor_data, scl_index, cloud_classes, filled_mask)
			total_filled += filled
			cloud_fraction = compute_cloud_fraction(base_data[scl_index], cloud_classes)
			logger.debug(
				f"[Sentinel] {tile} donor {donor_item.id} filled {filled} pixel(s); "
				f"remaining cloud fraction {cloud_fraction:.4%}"
			)
		except Exception as exp:
			logger.error(f"[Sentinel] {tile} donor {donor_item.id} skipped — {repr(exp)}")
		finally:
			shutil.rmtree(donor_dir, ignore_errors=True)

	if total_filled:
		write_stack(stacked_path, base_data, descriptions, profile)
		logger.debug(
			f"[Sentinel] {tile} composite filled {total_filled} pixel(s) total; "
			f"final cloud fraction {cloud_fraction:.4%}"
		)
		# Persist the pre-fill base alongside the filled composite so the two can
		# be compared. Only in local mode, and only because pixels changed — its
		# presence itself signals that the fill did something.
		if original_snapshot is not None:
			base_name, _ext = os.path.splitext(stacked_path)
			original_path = f"{base_name}_original.tif"
			write_stack(original_path, original_snapshot, descriptions, profile)
			logger.debug(f"[Sentinel] {tile} saved pre-fill original to {original_path}")
	else:
		logger.info(f"[Sentinel] {tile} no donor pixels applied; base retained as-is")

	return cloud_fraction


def _process_item(
	stac_item,
	donor_items,
	config,
	download_func,
	output_path,
	s3_mode,
	s3_bucket,
	s3_prefix,
	output_connector,
	monthly_cloud_fill,
	cloud_fill_scl_classes,
	cloud_fill_done_threshold,
	on_status_update,
):
	"""Download, stack, (optionally) cloud-fill, and place/upload a single
	STAC item — the parallel-safe half of the old per-iteration loop body.

	Every path this touches is derived from stac_item.id / tile / date, so two
	items never write into the same directory; that's what makes this safe to
	call concurrently from multiple threads. It deliberately does NOT support
	partition_size: partitioning decides an item's folder from the *cumulative*
	size of the partition after prior items, which is an inherently sequential
	decision (see process_sentinel_data). This function is therefore only ever
	invoked when max_partition_bytes is None or s3_mode is on.

	Exceptions are caught and logged here, mirroring the original per-item
	try/except, so one item's failure never aborts the batch and never
	propagates out of a worker thread. Returns True on success (including a
	"already in S3, skipped" no-op), False if the item errored out.
	"""
	current_output_path = None
	try:
		tile_orbit = "{}-{}".format(stac_item.properties["grid:code"], stac_item.properties["sat:relative_orbit"])

		if s3_mode:
			year = stac_item.datetime.year
			month = stac_item.datetime.month
			day = stac_item.datetime.day
			collection_id = stac_item.collection_id.upper()
			item_prefix = (
				f"{collection_id}/{year}/{month}/{day}/{stac_item.id}"
				if s3_prefix == ""
				else f"{tile_orbit}/{stac_item.id}"
			)

			if output_connector.item_exists_in_s3(s3_bucket, item_prefix):
				logger.info(f"[Sentinel] {stac_item.id} already exists in S3 — skipping")
				return True

			current_output_path = os.path.join(output_path, tile_orbit, stac_item.id)
		else:
			year = stac_item.datetime.year
			month = stac_item.datetime.month
			day = stac_item.datetime.day
			collection_id = stac_item.collection_id.upper()
			current_output_path = os.path.join(output_path, collection_id, str(year), str(month), str(day), stac_item.id)

		os.makedirs(current_output_path, exist_ok=True)

		if download_func:
			logger.info(f"[Sentinel] ⬇️	Downloading item {stac_item.id}")
			download_func(config, stac_item, current_output_path)

		downloaded_filenames = get_downloaded_filenames(current_output_path)

		if config["sentinel"].get("stack_all_bands", True):
			logger.debug(f"[Sentinel] Stacking bands {stac_item.id} to GeoTIFF...")
			if on_status_update: on_status_update(f"[Sentinel] Stacking bands {stac_item.id} to GeoTIFF...")

			stacked_bands_filename = f"{stac_item.id}.tif"
			stack_tile_bands(current_output_path, config["sentinel"]["target_resolution"], current_output_path, stacked_bands_filename)

			# In fill mode the base has now contributed its stacked cube,
			# so drop its raw source bands immediately — otherwise they sit
			# on disk through the entire (potentially long) donor loop.
			if monthly_cloud_fill:
				for base_band in get_downloaded_filenames(current_output_path):
					os.remove(str(base_band))

			if monthly_cloud_fill:
				stacked_path = os.path.join(current_output_path, stacked_bands_filename)
				tile = stac_item.properties.get("grid:code", stac_item.id)
				cloud_fraction = stacked_cloud_fraction(stacked_path, cloud_fill_scl_classes)
				logger.debug(
					f"[Sentinel] {tile} base cloud fraction {cloud_fraction:.4%} "
					f"(threshold {cloud_fill_done_threshold:.4%}, {len(donor_items)} donor(s) available)"
				)
				if composite_is_done(cloud_fraction, cloud_fill_done_threshold):
					logger.debug(
						f"[Sentinel] {tile} composite done at base — "
						f"skipping remaining month imagery"
					)
				else:
					_fill_from_donors(
						config, download_func, stac_item, donor_items,
						current_output_path, stacked_path,
						cloud_fill_scl_classes, cloud_fill_done_threshold,
						cloud_fraction, on_status_update, s3_mode,
					)

			# Re-glob so we only remove source bands still on disk: in fill
			# mode the base's bands were already cleaned right after stacking
			# (and each donor's bands were removed as it contributed).
			for downloaded_filename in get_downloaded_filenames(current_output_path):
				os.remove(str(downloaded_filename))
		elif config["sentinel"].get("convert_to_tiff", True):
			logger.debug(f"[Sentinel] Converting {stac_item.id} to GeoTIFF...")
			if on_status_update: on_status_update(f"Resampling {stac_item.id} to GeoTIFF...")
			convert_image(stac_item, current_output_path, current_output_path, config["sentinel"]["write_metadata"], config["sentinel"]["load_swir"])

			if config["sentinel"].get("save_swir", True):
				downloaded_filenames = [f for f in downloaded_filenames if "B11_20m" not in str(f)]

			for downloaded_filename in downloaded_filenames:
				os.remove(str(downloaded_filename))

		if s3_mode:
			year = stac_item.datetime.year
			month = stac_item.datetime.month
			day = stac_item.datetime.day
			collection_id = stac_item.collection_id.upper()
			item_prefix = f"{collection_id}/{year}/{month}/{day}/{stac_item.id}" if s3_prefix == "" else f"{tile_orbit}/{stac_item.id}"
			logger.info(f"[Sentinel] Uploading {stac_item.id} to s3")
			if on_status_update: on_status_update(f"Uploading {stac_item.id} to S3...")
			upload_ok = _upload_item_to_s3(output_connector, s3_bucket, current_output_path, item_prefix)
			if not upload_ok:
				logger.error(f"[Sentinel] Upload failed for item {stac_item.id} — skipping")

		return True
	except Exception as exp:
		logger.error(f"[Sentinel] downloading item {stac_item.id} — {repr(exp)} - skipping")
		return False
	finally:
		if s3_mode and current_output_path is not None:
			shutil.rmtree(Path(current_output_path).parent, ignore_errors=True)


def process_sentinel_data(
	output_path,
	start_date,
	end_date,
	search_bbox,
	max_cloud_cover,
	partition_size,
	partition_unit,
	mgrs_tile,
	download_func,
	monthly_cloud_fill=False,
	on_status_update=None,
	on_progress_update=None
):
	config = load_config("config.yaml")
	output_cfg = config.get("output", {})
	s3_mode = output_cfg.get("destination") == "s3"

	# Cloud-fill settings (only consulted when monthly_cloud_fill is on).
	cloud_fill_scl_classes = config["sentinel"].get("cloud_fill_scl_classes", [3, 8, 9, 10])
	cloud_fill_done_threshold = float(config["sentinel"].get("cloud_fill_done_threshold_pct", 0.0))

	# Threading settings.
	parallel_downloads = config["sentinel"].get("parallel_downloads", False)
	max_workers = int(config["sentinel"].get("max_workers", 4))

	if s3_mode:
		s3_cfg = output_cfg.get("s3", {})
		s3_bucket = s3_cfg.get("bucket", "")
		s3_prefix = s3_cfg.get("prefix", "")
		output_connector = S3ConnectorFactory.create(s3_cfg)
		output_path = s3_cfg["local_os_download_path"]
		logger.debug(f"[Sentinel] S3 mode — temp dir: {output_path}, destination: s3://{s3_bucket}/{s3_prefix}")
	else:
		s3_bucket = s3_prefix = output_connector = None
		os.makedirs(output_path, exist_ok=True)

	# Validate partition config (ignored in S3 mode)
	if not s3_mode and partition_size is not None:
		partition_unit = partition_unit.upper()
		if partition_unit not in UNIT_TO_BYTES:
			raise ValueError(
				f"Unsupported partition_unit '{partition_unit}'. "
				f"Choose from: {list(UNIT_TO_BYTES)}"
			)
		max_partition_bytes = partition_size * UNIT_TO_BYTES[partition_unit]
	else:
		max_partition_bytes = None

	# Partitioning rolls items into folders based on the *cumulative* size
	# after each prior item — that decision is inherently sequential, so
	# parallel downloads are only allowed when there's no partitioning to
	# coordinate (or in S3 mode, where partitioning is already ignored).
	use_parallel = parallel_downloads and (s3_mode or max_partition_bytes is None)
	if parallel_downloads and not use_parallel:
		logger.warning(
			"[Sentinel] parallel_downloads is enabled but partition_size is set; "
			"partition rollover requires sequential processing, so falling back "
			"to a single-threaded run for this call."
		)

	# Search
	logger.info(f"[Sentinel] Searching for data ({start_date.date()} → {end_date.date()})...")
	if on_status_update:
		on_status_update("Searching for data...")

	# In monthly cloud-fill mode, scene-level max_cloud_cover filtering is
	# ignored so the true chronological base and partly-cloudy donors survive.
	search_cloud_cover = None if monthly_cloud_fill else max_cloud_cover
	stac_items = search_items(search_bbox, start_date, end_date, search_cloud_cover, mgrs_tile)

	work_units = None
	if monthly_cloud_fill:
		# Pool every relative orbit of each tile into one composite work unit:
		# the earliest image is the base, the rest are chronological donors.
		# A bbox spanning multiple MGRS tiles yields one independent work unit
		# (and therefore one independent composite) per distinct grid:code.
		# one_image_per_tile_orbit is bypassed on purpose.
		before_count = len(stac_items)
		work_units = _group_items_by_tile(stac_items)
		stac_items = [base for base, _donors in work_units]
		logger.debug(
			f"[Sentinel] monthly_cloud_fill enabled — grouped {before_count} item(s) "
			f"into {len(work_units)} tile composite(s) (earliest per tile as base)"
		)
	elif config["sentinel"].get("one_image_per_tile_orbit", False):
		before_count = len(stac_items)
		stac_items = _filter_earliest_per_tile_orbit(stac_items)
		logger.debug(
			f"[Sentinel] one_image_per_tile_orbit enabled — reduced {before_count} item(s) "
			f"to {len(stac_items)} (earliest per tile-orbit)"
		)

	if not stac_items:
		logger.info("[Sentinel] No items found.")
		if s3_mode:
			shutil.rmtree(output_path, ignore_errors=True)
		return False, "No items found."

	total_items = len(stac_items)
	logger.info(f"[Sentinel] Found {total_items} item(s)")

	# In fill mode the unit of work is a per-tile monthly composite, not a raw
	# image, so progress is reported per tile-composite. Off, it stays per-image.
	progress_event = "composite_complete" if monthly_cloud_fill else "image_complete"

	if on_progress_update:
		on_progress_update(progress_event, 0, total_items)

	try:
		if use_parallel:
			logger.info(f"[Sentinel] parallel_downloads enabled — using {max_workers} worker thread(s)")
			progress_lock = threading.Lock()
			completed = 0

			def _run(index):
				item = stac_items[index]
				donors = work_units[index][1] if monthly_cloud_fill else []
				if monthly_cloud_fill and on_status_update:
					composite_tile = item.properties.get("grid:code", item.id)
					on_status_update(f"[Sentinel] Compositing tile {composite_tile}...")
				return _process_item(
					item, donors, config, download_func, output_path,
					s3_mode, s3_bucket, s3_prefix, output_connector,
					monthly_cloud_fill, cloud_fill_scl_classes, cloud_fill_done_threshold,
					on_status_update,
				)

			with ThreadPoolExecutor(max_workers=max_workers) as executor:
				futures = {executor.submit(_run, i): i for i in range(total_items)}
				for future in as_completed(futures):
					future.result()  # _process_item already caught/logged its own errors
					with progress_lock:
						completed += 1
						if on_progress_update:
							on_progress_update(progress_event, completed, total_items)
		else:
			partition_index = 0

			for i in range(total_items):
				# Reset per iteration. Without this, an S3-skip on the first item
				# leaves this undefined and the `finally` block below raises
				# UnboundLocalError, which propagates out of the whole function
				# instead of being caught by this iteration's `except`. On later
				# iterations a stale value would instead cause `finally` to
				# rmtree a directory from a *previous* item.
				current_output_path = None
				try:
					stac_item = stac_items[i]
					donor_items = work_units[i][1] if monthly_cloud_fill else []

					# In fill mode announce the tile-composite unit (not the raw image).
					if monthly_cloud_fill and on_status_update:
						composite_tile = stac_item.properties.get("grid:code", stac_item.id)
						on_status_update(
							f"[Sentinel] Compositing tile {composite_tile} ({i + 1}/{total_items})..."
						)

					tile_orbit = "{}-{}".format(stac_item.properties["grid:code"], stac_item.properties["sat:relative_orbit"])

					if s3_mode:
						year = stac_item.datetime.year
						month = stac_item.datetime.month
						day = stac_item.datetime.day
						collection_id = stac_item.collection_id.upper()
						item_prefix = (
							f"{collection_id}/{year}/{month}/{day}/{stac_item.id}"
							if s3_prefix == ""
							else f"{tile_orbit}/{stac_item.id}"
						)

						if output_connector.item_exists_in_s3(s3_bucket, item_prefix):
							logger.info(f"[Sentinel] {stac_item.id} already exists in S3 — skipping")
							if on_progress_update:
								on_progress_update(progress_event, i + 1, total_items)
							continue

						current_output_path = os.path.join(output_path, tile_orbit, stac_item.id)
					else:
						# Resolve the base path (with or without partition folder)
						if max_partition_bytes is not None:
							current_partition_path = os.path.join(output_path, _partition_label(partition_index))
							os.makedirs(current_partition_path, exist_ok=True)
							base_path = current_partition_path
						else:
							base_path = output_path

						year = stac_item.datetime.year
						month = stac_item.datetime.month
						day = stac_item.datetime.day
						collection_id = stac_item.collection_id.upper()
					
						current_output_path = os.path.join(base_path, collection_id, str(year), str(month), str(day), stac_item.id)

					os.makedirs(current_output_path, exist_ok=True)

					# Download
					if download_func:
						logger.info(f"[Sentinel] ⬇️	Downloading item {i + 1}/{total_items}: {stac_item.id}")
						download_func(config, stac_item, current_output_path)

					downloaded_filenames = get_downloaded_filenames(current_output_path)

					# Resample & Convert
					if config["sentinel"].get("stack_all_bands", True):
						logger.debug(f"[Sentinel] Stacking bands {stac_item.id} to GeoTIFF...")
						if on_status_update: on_status_update(f"[Sentinel] Stacking bands {stac_item.id} to GeoTIFF...")

						stacked_bands_filename = f"{stac_item.id}.tif"
						stack_tile_bands(current_output_path, config["sentinel"]["target_resolution"], current_output_path, stacked_bands_filename)

						# In fill mode the base has now contributed its stacked cube,
						# so drop its raw source bands immediately — otherwise they sit
						# on disk through the entire (potentially long) donor loop.
						if monthly_cloud_fill:
							for base_band in get_downloaded_filenames(current_output_path):
								os.remove(str(base_band))

						# Monthly cloud-fill: measure the base's remaining cloud fraction
						# from its SCL band. If it is already clear enough (≤ threshold),
						# the composite is done — this base is the final product and the
						# rest of the month is skipped for this tile. Otherwise, pull the
						# tile's later same-month images one at a time and fill the base's
						# cloudy pixels until the composite is done or donors run out.
						if monthly_cloud_fill:
							stacked_path = os.path.join(current_output_path, stacked_bands_filename)
							tile = stac_item.properties.get("grid:code", stac_item.id)
							cloud_fraction = stacked_cloud_fraction(stacked_path, cloud_fill_scl_classes)
							logger.debug(
								f"[Sentinel] {tile} base cloud fraction {cloud_fraction:.4%} "
								f"(threshold {cloud_fill_done_threshold:.4%}, {len(donor_items)} donor(s) available)"
							)
							if composite_is_done(cloud_fraction, cloud_fill_done_threshold):
								logger.debug(
									f"[Sentinel] {tile} composite done at base — "
									f"skipping remaining month imagery"
								)
							else:
								cloud_fraction = _fill_from_donors(
									config, download_func, stac_item, donor_items,
									current_output_path, stacked_path,
									cloud_fill_scl_classes, cloud_fill_done_threshold,
									cloud_fraction, on_status_update, s3_mode,
								)

						# Re-glob so we only remove source bands still on disk: in fill
						# mode the base's bands were already cleaned right after stacking
						# (and each donor's bands were removed as it contributed).
						for downloaded_filename in get_downloaded_filenames(current_output_path):
							os.remove(str(downloaded_filename))
					elif config["sentinel"].get("convert_to_tiff", True):
						logger.debug(f"[Sentinel] Converting {stac_item.id} to GeoTIFF...")
						if on_status_update: on_status_update(f"Resampling {stac_item.id} to GeoTIFF...")
						convert_image(stac_item, current_output_path, current_output_path, config["sentinel"]["write_metadata"], config["sentinel"]["load_swir"])

						if config["sentinel"].get("save_swir", True):
							downloaded_filenames = [f for f in downloaded_filenames if "B11_20m" not in str(f)]

						for downloaded_filename in downloaded_filenames:
							os.remove(str(downloaded_filename))

					if s3_mode:
						year = stac_item.datetime.year
						month = stac_item.datetime.month
						day = stac_item.datetime.day
						collection_id = stac_item.collection_id.upper()

						# Upload item files to S3 then clean up temp
						item_prefix = f"{collection_id}/{year}/{month}/{day}/{stac_item.id}" if s3_prefix == "" else f"{tile_orbit}/{stac_item.id}"
						logger.info(f"[Sentinel] Uploading {stac_item.id} to s3")
						if on_status_update: on_status_update(f"Uploading {stac_item.id} to S3...")
						upload_ok = _upload_item_to_s3(output_connector, s3_bucket, current_output_path, item_prefix)
						if not upload_ok:
							logger.error(f"[Sentinel] Upload failed for item {stac_item.id} — skipping")
					else:
						# Check partition size and roll over if needed
						if max_partition_bytes is not None:
							current_partition_size = _get_folder_size_bytes(current_partition_path)
							if current_partition_size > max_partition_bytes:
								logger.debug(f"[Sentinel] Partition {partition_index} full — rolling over to next partition")
								partition_index += 1
								new_partition_path = os.path.join(output_path, _partition_label(partition_index))
								new_output_path = os.path.join(new_partition_path, tile_orbit, stac_item.id)
								os.makedirs(os.path.dirname(new_output_path), exist_ok=True)
								shutil.move(current_output_path, new_output_path)

					if on_progress_update:
						on_progress_update(progress_event, i + 1, total_items)
				except Exception as exp:
					error_message = repr(exp)
					logger.error(f"[Sentinel] downloading item {stac_item.id} — {error_message} - skipping")
				finally:
					if s3_mode and current_output_path is not None:
						shutil.rmtree(Path(current_output_path).parent, ignore_errors=True)
	finally:
		if s3_mode:
			shutil.rmtree(output_path, ignore_errors=True)

	logger.info(f"[Sentinel] All {total_items} item(s) processed.")
	return True, "Processing Download Sentinel-2 Completed"