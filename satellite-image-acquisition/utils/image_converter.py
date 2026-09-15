import re
import os
import json
import numpy as np
import rasterio
from skimage.transform import resize
from datetime import datetime, timezone
from rasterio.io import DatasetReader
from rasterio.warp import transform as rio_transform
from rasterio.enums import ColorInterp
from pathlib import Path
from typing import Tuple

EXPECTED_SHAPE = (10980, 10980)
DEFAULT_RESOLUTION = 10.0

def generate_image_name(image_id: str) -> str:
	"""
	Strip processing baseline (e.g. _N0511) and trailing second date,
	keeping only: SAT_MSIL2A_<sensing>_R<orbit>_T<tile>
	"""
	regex = re.compile(r"^(S2A|S2B|S2C|S2D)_MSIL2A_(\d{8}T\d{6})(?:_N(\d{4}))?_R(\d{3})_T([0-9A-Z]{5})(?:_(\d{8}T\d{6}))?$")
	m = regex.match(image_id)
	if not m:
		return image_id
	return "{}_MSIL2A_{}_R{}_T{}".format(m.group(1), m.group(2), m.group(4), m.group(5))

def convert_reflectance(reflec):
	"""
	Convert reflectance in [0,1] (H,W,C) to uint8 (C,H,W).
	Uses rounding to reduce systematic downward bias vs truncation.
	"""
	try:
		reflec = np.clip(reflec, 0.0, 1.0)
		chw = np.transpose(reflec, (2, 0, 1)) * 255.0
		return np.rint(chw).astype(np.uint8)
	except Exception as exp:
		raise exp
	
def extract_lat_lon_from_image(ref_im: DatasetReader) -> Tuple[float, float]:
	if ref_im.crs is None:
		raise ValueError("Raster has no CRS")
	x, y = ref_im.transform * (ref_im.width / 2.0, ref_im.height / 2.0)
	lon, lat = rio_transform(ref_im.crs, "EPSG:4326", [x], [y])
	return float(lat[0]), float(lon[0])

def estimate_resolution(ref_im: DatasetReader, default_resolution) -> float:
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
	
def build_metadata(image_file, imaging_z, platform_name, platform_id, mission_number, op_unit, lat, lon, height, width, resolution) -> dict:
	return {
		"BasicData": {
			"sensorId": image_file,
			"sensorName": "Sentinel",
			"sensorType": "PAN_MSI",
			"imageFile": image_file,
			"imagingTime": imaging_z,
			"prevImagingTime": None,
			"nextImagingTime": None,
			"height": height,
			"width": width,
			"resolution": resolution,
		},
		"CameraData": {
			"focalLengthInPixelsX": 78600,
			"focalLengthInPixelsY": 78600,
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
			"cameraMake": "ESA",
			"cameraModel": "PUSH-BROOM",
			"focalId": None,
			"exposureDuration": None,
			"fnumber": None,
		},
		"CameraPosition": {
			"gpsLatitude": lat,
			"gpsLongitude": lon,
			"gpsAltitude": 786000.0,
			"relativeAltitude": None,
			"losAzimuth": 0.0,
			"losPitch": -90.0,
			"losRoll": 0.0,
		},
		"PlatformData": {
			"platformName": platform_name,
			"PlatformId": platform_id,
			"trueCourse": None,
			"groundSpeed": None,
			"mslAltitude": None,
			"platformYaw": None,
			"platformPitch": None,
			"platformRoll": None,
		},
		"Operational": {
			"missionNumber": mission_number,
			"operationUnit": op_unit,
		},
		"SensorSpecificData": {
			"state": 0.0,
			"sixDofSource": "SAFE_METADATA",
			"groundRef": None,
		},
	}  

def extract_metadata_from_filename(image_filename):
	SAT_NAMES = {
		"S2A": "Sentinel-2A",
		"S2B": "Sentinel-2B",
		"S2C": "Sentinel-2C",
		"S2D": "Sentinel-2D",
	}	
	regex = re.compile(r"^(S2A|S2B|S2C|S2D)_MSIL2A_(\d{8}T\d{6})(?:_N(\d{4}))?_R(\d{3})_T([0-9A-Z]{5})(?:_(\d{8}T\d{6}))?$")
	match = regex.match(image_filename)

	sat, sensing, baseline, orbit, tile5 = match.group(1), match.group(2), match.group(3), match.group(4), match.group(5)
	dt = datetime.strptime(sensing, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)

	imaging_z = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
	platform_name = SAT_NAMES.get(sat, sat)
	platform_id = sat
	mission_number = "{}_{}".format(sat, dt.strftime('%d%m%Y'))
	op_unit = "T{}".format(tile5)

	return imaging_z, platform_name, platform_id, mission_number, op_unit

def write_image_metadata(image_name: str, output_path: Path, lat: float, lon: float, height: int, width: int, resolution: float):
	imaging_z, platform_name, platform_id, mission_number, op_unit = extract_metadata_from_filename(image_name)

	metadata_path = os.path.join(output_path, "{}_MD.json".format(image_name))

	metadata = build_metadata(image_name, imaging_z, platform_name, platform_id, mission_number, op_unit, lat, lon, height, width, resolution)

	with open(metadata_path, "w", encoding="utf-8") as fp:
		json.dump(metadata, fp, indent=4)

def order_filenames_by_bands(filenames, ordered_bands):
    band_to_rank = {band: i for i, band in enumerate(ordered_bands)}

    def get_sort_key(filename):
        for band in ordered_bands:
            if band in str(filename):
                return band_to_rank[band]
        return len(ordered_bands)

    # Drop filenames that don't match any band in ordered_bands
    filtered = [f for f in filenames if get_sort_key(f) != len(ordered_bands)]

    return sorted(filtered, key=get_sort_key)

def read_aligned(ref_path, other_path, ref_band=1, other_band=1, resampling="bilinear"):
	"""
	Read a band from ref_path and a band from other_path, both as arrays on
	ref_path's grid.

	If the two files already share the same transform/CRS/shape, other_band
	is read directly (no resampling). Otherwise other_band is reprojected
	onto ref_path's grid -- this is what handles e.g. a 20m SWIR file being
	aligned to a 10m NIR file.

	Returns (ref_array, other_array, profile) with matching shapes.
	"""
	from rasterio.warp import reproject, Resampling

	RESAMPLING_METHODS = {
		"nearest": Resampling.nearest,
		"bilinear": Resampling.bilinear,
		"cubic": Resampling.cubic,
	}

	if resampling not in RESAMPLING_METHODS:
		raise ValueError(f"resampling must be one of {list(RESAMPLING_METHODS)}, got {resampling!r}")

	with rasterio.open(ref_path) as ref_src, rasterio.open(other_path) as other_src:
		ref = ref_src.read(ref_band).astype("float32")

		same_grid = (
			ref_src.transform == other_src.transform
			and ref_src.crs == other_src.crs
			and ref_src.shape == other_src.shape
		)

		if same_grid:
			other = other_src.read(other_band).astype("float32")
		else:
			other = np.empty(ref.shape, dtype="float32")
			reproject(
				source=rasterio.band(other_src, other_band),
				destination=other,
				src_transform=other_src.transform,
				src_crs=other_src.crs,
				dst_transform=ref_src.transform,
				dst_crs=ref_src.crs,
				resampling=RESAMPLING_METHODS[resampling],
			)

	return ref, other

def load_image(stac_item, image_path, load_swir=False):
	# Initialize an empty array to hold the image data
	img = np.empty((EXPECTED_SHAPE[0], EXPECTED_SHAPE[1], 0))
	bands_filenames = list(Path(image_path).rglob("*.jp2"))
	ordered_filenames = order_filenames_by_bands(bands_filenames, ["B04_10m", "B03_10m", "B02_10m", "B08_10m"])

	if load_swir:
		ordered_filenames = order_filenames_by_bands(bands_filenames, ["B04_10m", "B03_10m", "B02_10m", "B08_10m", "B11_20m"])

	for band_path in ordered_filenames:
		with rasterio.open(band_path) as dataset:
			img_band = dataset.read(1)  # Read the band data using rasterio
			img_band = resize(img_band, EXPECTED_SHAPE, order=0, preserve_range=True, anti_aliasing=False) 

			img_band = np.expand_dims(img_band, axis=-1)

			# Concatenate along the last axis (channels)
			img = np.concatenate((img, img_band), axis=-1)

	return img, ordered_filenames[0]

def save_rgbnir_image(img_to_save, georef_img, output_filename, num_channels=4):
	if img_to_save.ndim != 3 or img_to_save.shape[0] != num_channels:
		raise ValueError(f"Expected shape ({num_channels}, H, W), got {img_to_save.shape}")
	if img_to_save.dtype != np.uint8:
		raise ValueError(f"Expected dtype uint8, got {img_to_save.dtype}")
	
	profile = georef_img.profile.copy()
	profile.update({
		"driver": "GTiff",
		"count": num_channels,
		"dtype": "uint8",
		"predictor": 2,
		"interleave": "pixel",
		"compress": "LZMA",
		"tiled": True,
		"blockxsize": 256,
		"blockysize": 256,
		"nodata": None,
	})

	if num_channels > 4:
		with rasterio.open(output_filename, "w", **profile, PHOTOMETRIC="RGB", ALPHA="UNSPECIFIED",) as dst:
			dst.write(img_to_save)
			dst.colorinterp = (
				ColorInterp.red,
				ColorInterp.green,
				ColorInterp.blue,
				ColorInterp.undefined,
				ColorInterp.undefined
			)
			dst.set_band_description(1, "Red")
			dst.set_band_description(2, "Green")
			dst.set_band_description(3, "Blue")
			dst.set_band_description(4, "NIR")	
			dst.set_band_description(5, "SWIR")		
	else:
		with rasterio.open(output_filename, "w", **profile, PHOTOMETRIC="RGB", ALPHA="UNSPECIFIED",) as dst:
			dst.write(img_to_save)
			dst.colorinterp = (
				ColorInterp.red,
				ColorInterp.green,
				ColorInterp.blue,
				ColorInterp.undefined,
			)
			dst.set_band_description(1, "Red")
			dst.set_band_description(2, "Green")
			dst.set_band_description(3, "Blue")
			dst.set_band_description(4, "NIR")	

def convert_image(stac_item, image_path, image_output_folder, write_metadata=True, load_swir=False):
	print("Start exporting image for {}".format(stac_item.id))

	image_name = generate_image_name(stac_item.id)

	output_filename = os.path.join(image_output_folder, "{}.tif".format(image_name))
	
	print("Start loading image {}".format(stac_item.id))
	
	loaded_image, ref_image_path = load_image(stac_item, image_path, load_swir)
	loaded_image = loaded_image.astype(np.float32) / 1e4

	print("Finished loading image {}".format(stac_item.id))

	print("Start converting reflectance for {}".format(stac_item.id))
	image_rgbnir = convert_reflectance(loaded_image)
	print("Finished converting reflectance for {}".format(stac_item.id))

	with rasterio.open(ref_image_path) as ref_img:
		print("Start saving rgbnir for {}".format(stac_item.id))
		num_channels = 5 if load_swir else 4
		save_rgbnir_image(image_rgbnir, ref_img, output_filename, num_channels)
		print("Finished saving rgbnir for {}".format(stac_item.id))

		print("Start exporting metadata for {}".format(stac_item.id))
		lat, lon = extract_lat_lon_from_image(ref_img)
		h, w = int(ref_img.height), int(ref_img.width)
		res = estimate_resolution(ref_img, DEFAULT_RESOLUTION)

		if write_metadata:
			write_image_metadata(image_name, image_output_folder, lat, lon, h, w, res)
		print("Finished exporting metadata for {}".format(stac_item.id))

	print("Finished exporting image for {} to {} with name {}".format(stac_item.id, image_output_folder, image_name))        