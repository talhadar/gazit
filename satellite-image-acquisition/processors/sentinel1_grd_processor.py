import os
import json
import logging
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.config import load_config
from utils.data_fetcher import STACDataFetcherFactory
from utils.s3_connector import S3ConnectorFactory
import warnings
import rasterio
from rasterio.transform import Affine

logger = logging.getLogger(__name__)

UNIT_TO_BYTES = {
    "B":  1,
    "KB": 1024,
    "MB": 1024 ** 2,
    "GB": 1024 ** 3,
    "TB": 1024 ** 4,
}


def _get_folder_size_bytes(folder_path):
    return sum(f.stat().st_size for f in Path(folder_path).rglob("*") if f.is_file())


def _partition_label(idx):
    return f"part_{idx:04d}"


def _get_s3_prefix(stac_item):
    """Derive the S3 prefix (path to .SAFE dir) for a Sentinel-1 STAC item."""
    for asset in stac_item.assets.values():
        href = getattr(asset, "href", "") or ""
        if ".SAFE" in href:
            safe_end = href.find(".SAFE") + len(".SAFE")
            raw = href[:safe_end]
            for strip_prefix in (
                "s3://eodata/",
                "https://eodata.dataspace.copernicus.eu/eodata/",
                "https://eodata.dataspace.copernicus.eu/",
                "/eodata/",
            ):
                if raw.startswith(strip_prefix):
                    raw = raw[len(strip_prefix):]
                    break
            return raw.strip("/")

    # Fallback: construct from item datetime + id
    dt = stac_item.datetime
    return f"Sentinel-1/SAR/GRD/{dt.year}/{dt.month}/{dt.day}/{stac_item.id}.SAFE"


def _search_items(bbox, start_date, end_date, acquisition_mode=None, pass_direction=None, relative_orbit=None):
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    config = load_config("config.yaml")
    cfg = config["sentinel1_grd"]
    fetcher = STACDataFetcherFactory.create(cfg["catalog_type"], cfg["catalog_url"])
    items = list(fetcher.fetch_data_with_retry(
        cfg["collections"], start_str, end_str, config["stac_query_limit"], bbox=bbox
    ))
    if acquisition_mode and acquisition_mode.lower() not in ("all", ""):
        items = [it for it in items
                 if (it.properties.get("sar:instrument_mode") or "").upper() == acquisition_mode.upper()]
    if pass_direction and pass_direction.lower() not in ("both", ""):
        items = [it for it in items
                 if (it.properties.get("sat:orbit_state") or "").lower() == pass_direction.lower()]
    if relative_orbit is not None:
        items = [it for it in items
                 if it.properties.get("sat:relative_orbit") == relative_orbit]
    return items


def convert_tiff(src_path: Path, dst_path: Path) -> None:
    logger.info(f"[Sentinel-1 GRD]   Opening {src_path.name} for conversion")
    with rasterio.open(src_path) as src:
        data = src.read()
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        gcps, gcp_crs = src.gcps
        tags = src.tags()
        logger.info(f"[Sentinel-1 GRD]   Source: {src.count} band(s), {src.width}x{src.height}px, dtype={src.dtypes[0]}, driver={profile.get('driver')}")

    profile.update({
        "driver": "GTiff",
        "compress": None,
        "tiled": False,
        "interleave": "band",
    })

    # Remove these keys entirely instead of setting to None
    for key in ("blockxsize", "blockysize", "compress", "crs", "transform"):
        profile.pop(key, None)

    has_gcps = len(gcps) > 0
    has_affine = crs is not None and transform != Affine.identity()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**tags)
            if has_gcps:
                logger.info(f"[Sentinel-1 GRD]   Copying {len(gcps)} GCPs with CRS: {gcp_crs}")
                dst.gcps = (gcps, gcp_crs)
            elif has_affine:
                logger.info(f"[Sentinel-1 GRD]   Copying affine transform with CRS: {crs}")
                dst.crs = crs
                dst.transform = transform
            else:
                logger.warning(f"[Sentinel-1 GRD]   {src_path.name} has no georeferencing (no CRS, no GCPs)")
    logger.info(f"[Sentinel-1 GRD]   Written → {dst_path.name}")


def download_scene(config, stac_item, meas_dir, anno_dir):
    """Download measurement TIFFs and annotation XMLs for one scene."""
    cfg = config["sentinel1_grd"]
    s3 = S3ConnectorFactory.create(cfg)
    bucket = cfg["bucket_name"]
    prefix = _get_s3_prefix(stac_item)
    logger.info(f"[Sentinel-1 GRD]   S3 prefix: s3://{bucket}/{prefix}")

    # Try to find individual files from STAC assets first
    meas_hrefs, anno_hrefs = [], []
    for asset in stac_item.assets.values():
        href = getattr(asset, "href", "") or ""
        if "/measurement/" in href and (href.endswith(".tiff") or href.endswith(".tif")):
            meas_hrefs.append(href)
        elif "/annotation/" in href and href.endswith(".xml"):
            anno_hrefs.append(href)

    if meas_hrefs:
        logger.info(f"[Sentinel-1 GRD]   Found {len(meas_hrefs)} measurement file(s) from STAC assets")
    else:
        logger.info(f"[Sentinel-1 GRD]   No measurement files in STAC assets — listing s3://{bucket}/{prefix}/measurement/")

    # Fall back to S3 listing if assets don't enumerate individual files
    if not meas_hrefs:
        meas_hrefs = [
            k for k in s3.list_objects(bucket, f"{prefix}/measurement/")
            if k.endswith(".tiff") or k.endswith(".tif")
        ]
        logger.info(f"[Sentinel-1 GRD]   S3 listing returned {len(meas_hrefs)} measurement file(s)")

    if anno_hrefs:
        logger.info(f"[Sentinel-1 GRD]   Found {len(anno_hrefs)} annotation file(s) from STAC assets")
    else:
        logger.info(f"[Sentinel-1 GRD]   No annotation files in STAC assets — listing s3://{bucket}/{prefix}/annotation/")

    if not anno_hrefs:
        anno_hrefs = [
            k for k in s3.list_objects(bucket, f"{prefix}/annotation/")
            if k.endswith(".xml")
        ]
        logger.info(f"[Sentinel-1 GRD]   S3 listing returned {len(anno_hrefs)} annotation file(s)")

    os.makedirs(meas_dir, exist_ok=True)
    os.makedirs(anno_dir, exist_ok=True)

    workers = cfg.get("download_workers", 2)
    all_jobs = [(h, meas_dir) for h in meas_hrefs] + [(h, anno_dir) for h in anno_hrefs]
    logger.info(f"[Sentinel-1 GRD]   Downloading {len(all_jobs)} file(s) with {workers} worker(s)")

    completed, failed = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(s3.download_files, bucket, href, out_dir): href
            for href, out_dir in all_jobs
        }
        for fut in as_completed(futures):
            href = futures[fut]
            try:
                fut.result()
                completed += 1
                logger.info(f"[Sentinel-1 GRD]   Downloaded ({completed}/{len(all_jobs)}): {href.split('/')[-1]}")
            except Exception as exc:
                failed += 1
                logger.warning(f"[Sentinel-1 GRD]   failed to download {href}: {exc}")

    logger.info(f"[Sentinel-1 GRD]   Download complete — {completed} succeeded, {failed} failed")


def _extract_polarizations(meas_dir):
    pols = set()
    for f in Path(meas_dir).glob("*.tif*"):
        name = f.stem.lower()
        for pol in ("vv", "vh", "hh", "hv"):
            if f"-{pol}-" in name:
                pols.add(pol.upper())
    return sorted(pols)


def _build_metadata(stac_item, meas_dir, product_id=None):
    props = stac_item.properties
    bbox = stac_item.bbox  # [west, south, east, north]
    polarizations = props.get("sar:polarizations") or _extract_polarizations(meas_dir)
    orbit_state = props.get("sat:orbit_state", "")
    return {
        "BasicData": {
            "imaging_time_utc": props.get("datetime", ""),
            "platform_name": (props.get("platform") or "").upper(),
            "product_id": product_id if product_id is not None else stac_item.id,
        },
        "CameraData": {
            "sensor": "C-SAR",
            "frequency_band": props.get("sar:frequency_band", "C"),
            "center_frequency_ghz": props.get("sar:center_frequency"),
            "product_type": props.get("sar:product_type", "GRD"),
        },
        "CameraPosition": {
            "bbox_west":  bbox[0],
            "bbox_south": bbox[1],
            "bbox_east":  bbox[2],
            "bbox_north": bbox[3],
            "center_lat": round((bbox[1] + bbox[3]) / 2, 6),
            "center_lon": round((bbox[0] + bbox[2]) / 2, 6),
        },
        "PlatformData": {
            "orbit_state":    orbit_state,
            "relative_orbit": props.get("sat:relative_orbit"),
            "absolute_orbit": props.get("sat:absolute_orbit"),
        },
        "SARData": {
            "polarizations":            polarizations,
            "acquisition_mode":         props.get("sar:instrument_mode", ""),
            "pass_direction":           orbit_state.capitalize(),
            "incidence_angle_near_deg": props.get("sar:incidence_angle_near"),
            "incidence_angle_far_deg":  props.get("sar:incidence_angle_far"),
        },
    }


def process_sentinel1_grd_data(
    output_path,
    start_date,
    end_date,
    search_bbox,
    partition_size,
    partition_unit,
    download_func,
    on_status_update=None,
    on_progress_update=None,
    acquisition_mode=None,
    pass_direction=None,
    relative_orbit=None,
):
    os.makedirs(output_path, exist_ok=True)

    if partition_size is not None:
        partition_unit = partition_unit.upper()
        if partition_unit not in UNIT_TO_BYTES:
            raise ValueError(f"Unsupported partition_unit '{partition_unit}'.")
        max_partition_bytes = partition_size * UNIT_TO_BYTES[partition_unit]
    else:
        max_partition_bytes = None

    logger.info(f"[Sentinel-1 GRD] Searching ({start_date.date()} → {end_date.date()}) | bbox={search_bbox}")
    if acquisition_mode and acquisition_mode.lower() not in ("all", ""):
        logger.info(f"[Sentinel-1 GRD]   Filter: acquisition_mode={acquisition_mode}")
    if pass_direction and pass_direction.lower() not in ("both", ""):
        logger.info(f"[Sentinel-1 GRD]   Filter: pass_direction={pass_direction}")
    if relative_orbit is not None:
        logger.info(f"[Sentinel-1 GRD]   Filter: relative_orbit={relative_orbit}")
    if on_status_update:
        on_status_update("Searching for Sentinel-1 GRD scenes...")

    stac_items = _search_items(search_bbox, start_date, end_date, acquisition_mode, pass_direction, relative_orbit)
    if not stac_items:
        logger.info("[Sentinel-1 GRD] No items found.")
        return False, "No items found."

    total = len(stac_items)
    logger.info(f"[Sentinel-1 GRD] Found {total} scene(s)")
    if on_progress_update:
        on_progress_update("image_complete", 0, total)

    config = load_config("config.yaml")
    partition_index = 0

    for i, stac_item in enumerate(stac_items):
        product_id = stac_item.id
        dt = stac_item.datetime
        date_str = dt.strftime("%Y-%m-%d") if dt else "unknown"

        logger.info(f"[Sentinel-1 GRD] Scene {i + 1}/{total}: {product_id} | date={date_str}")
        if on_status_update:
            on_status_update(f"Downloading scene {i + 1}/{total}: {product_id}")

        if max_partition_bytes is not None:
            current_partition_path = os.path.join(output_path, _partition_label(partition_index))
            os.makedirs(current_partition_path, exist_ok=True)
            base_path = current_partition_path
            logger.info(f"[Sentinel-1 GRD]   Writing to partition {_partition_label(partition_index)}")
        else:
            base_path = output_path

        strip_cog = config["sentinel1_grd"].get("strip_cog_suffix", False)
        product_id = Path(product_id).stem.removesuffix("_COG") if strip_cog else product_id
        scene_dir = os.path.join(base_path, date_str, product_id)
        meas_dir  = os.path.join(scene_dir, "measurement")
        anno_dir  = os.path.join(scene_dir, "annotation")
        logger.info(f"[Sentinel-1 GRD]   Output dir: {scene_dir}")

        try:
            if download_func:
                logger.info(f"[Sentinel-1 GRD]   Using custom download function")
                download_func(config, stac_item, meas_dir, anno_dir)
            else:
                download_scene(config, stac_item, meas_dir, anno_dir)

            tiff_files = list(Path(meas_dir).glob("*.tif*"))
            logger.info(f"[Sentinel-1 GRD]   Found {len(tiff_files)} TIFF(s) in measurement dir")
            for tiff_path in tiff_files:
                suffix = tiff_path.suffix
                stem = tiff_path.stem
                clean_stem = stem.removesuffix("-cog") if strip_cog else stem
                dst_path = tiff_path.with_name(clean_stem + suffix)
                tmp_path = tiff_path.with_name(clean_stem + ".tmp.tif")
                logger.info(f"[Sentinel-1 GRD]   Converting {tiff_path.name} → {dst_path.name}")
                if strip_cog:
                    convert_tiff(tiff_path, tmp_path)
                if strip_cog and dst_path != tiff_path:
                    tiff_path.unlink()
                    logger.info(f"[Sentinel-1 GRD]   Removed COG source: {tiff_path.name}")
                tmp_path.replace(dst_path)

            if strip_cog:
                xml_cog_files = list(Path(anno_dir).glob("*-cog.xml"))
                logger.info(f"[Sentinel-1 GRD]   Renaming {len(xml_cog_files)} COG annotation XML(s)")
                for xml_path in xml_cog_files:
                    new_name = xml_path.with_name(xml_path.stem.removesuffix("-cog") + ".xml")
                    xml_path.rename(new_name)
                    logger.info(f"[Sentinel-1 GRD]   Renamed {xml_path.name} → {new_name.name}")

            clean_product_id = product_id.removesuffix("_COG") if strip_cog else product_id
            metadata = _build_metadata(stac_item, meas_dir, clean_product_id)
            meta_path = os.path.join(scene_dir, f"{clean_product_id}_MD.json")
            with open(meta_path, "w") as fh:
                json.dump(metadata, fh, indent=2)
            logger.info(f"[Sentinel-1 GRD]   Metadata written: {Path(meta_path).name}")

        except Exception as exc:
            logger.error(f"[Sentinel-1 GRD] ERROR on {product_id}: {exc} — skipping")
            if on_progress_update:
                on_progress_update("image_complete", i + 1, total)
            continue

        # Partition rollover: if this scene pushed the partition over the limit, move it out
        if max_partition_bytes is not None:
            partition_size_bytes = _get_folder_size_bytes(current_partition_path)
            logger.info(f"[Sentinel-1 GRD]   Partition {_partition_label(partition_index)} size: {partition_size_bytes / (1024**2):.1f} MB / {max_partition_bytes / (1024**2):.1f} MB limit")
            if partition_size_bytes > max_partition_bytes:
                logger.info(f"[Sentinel-1 GRD]   Partition {partition_index} full — rolling over to partition {partition_index + 1}")
                partition_index += 1
                new_scene_dir = os.path.join(
                    output_path, _partition_label(partition_index), date_str, product_id
                )
                os.makedirs(os.path.dirname(new_scene_dir), exist_ok=True)
                shutil.move(scene_dir, new_scene_dir)
                logger.info(f"[Sentinel-1 GRD]   Moved scene to {new_scene_dir}")

        if on_progress_update:
            on_progress_update("image_complete", i + 1, total)
        logger.info(f"[Sentinel-1 GRD] Scene {i + 1}/{total} done")

    logger.info(f"[Sentinel-1 GRD] All {total} scene(s) processed.")
    return True, "Sentinel-1 GRD download completed."
