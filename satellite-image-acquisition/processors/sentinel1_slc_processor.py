import os
import json
import logging
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.config import load_config
from utils.data_fetcher import STACDataFetcherFactory
from utils.s3_connector import S3ConnectorFactory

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

    dt = stac_item.datetime
    return f"Sentinel-1/SAR/SLC/{dt.year}/{dt.month}/{dt.day}/{stac_item.id}.SAFE"


def _search_items(bbox, start_date, end_date, acquisition_mode=None, pass_direction=None, relative_orbit=None):
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    config = load_config("config.yaml")
    cfg = config["sentinel1_slc"]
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


def download_scene(config, stac_item, meas_dir, anno_dir):
    """Download measurement TIFFs and annotation XMLs for one SLC scene."""
    cfg = config["sentinel1_slc"]
    s3 = S3ConnectorFactory.create(cfg)
    bucket = cfg["bucket_name"]
    prefix = _get_s3_prefix(stac_item)

    logger.info(f"[Sentinel-1 SLC]   S3 prefix: s3://{bucket}/{prefix}")

    meas_hrefs, anno_hrefs = [], []
    for asset in stac_item.assets.values():
        href = getattr(asset, "href", "") or ""
        if "/measurement/" in href and (href.endswith(".tiff") or href.endswith(".tif")):
            meas_hrefs.append(href)
        elif "/annotation/" in href and href.endswith(".xml"):
            anno_hrefs.append(href)

    if not meas_hrefs:
        logger.info(f"[Sentinel-1 SLC]   No measurement assets in STAC item — listing s3://{bucket}/{prefix}/measurement/")
        meas_hrefs = [
            k for k in s3.list_objects(bucket, f"{prefix}/measurement/")
            if k.endswith(".tiff") or k.endswith(".tif")
        ]
    if not anno_hrefs:
        logger.info(f"[Sentinel-1 SLC]   No annotation assets in STAC item — listing s3://{bucket}/{prefix}/annotation/")
        anno_hrefs = [
            k for k in s3.list_objects(bucket, f"{prefix}/annotation/")
            if k.endswith(".xml")
        ]

    logger.info(f"[Sentinel-1 SLC]   Files to download: {len(meas_hrefs)} measurement, {len(anno_hrefs)} annotation")

    os.makedirs(meas_dir, exist_ok=True)
    os.makedirs(anno_dir, exist_ok=True)

    workers = cfg.get("download_workers", 1)
    all_jobs = [(h, meas_dir) for h in meas_hrefs] + [(h, anno_dir) for h in anno_hrefs]

    completed = 0
    total_jobs = len(all_jobs)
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
                logger.info(f"[Sentinel-1 SLC]   Downloaded ({completed}/{total_jobs}): {href.split('/')[-1]}")
            except Exception as exc:
                logger.warning(f"[Sentinel-1 SLC]   failed to download {href}: {exc}")


def _extract_polarizations(meas_dir):
    pols = set()
    for f in Path(meas_dir).glob("*.tif*"):
        name = f.stem.lower()
        for pol in ("vv", "vh", "hh", "hv"):
            if f"-{pol}-" in name:
                pols.add(pol.upper())
    return sorted(pols)


def _build_metadata(stac_item, meas_dir):
    props = stac_item.properties
    bbox = stac_item.bbox  # [west, south, east, north]
    polarizations = props.get("sar:polarizations") or _extract_polarizations(meas_dir)
    orbit_state = props.get("sat:orbit_state", "")
    return {
        "BasicData": {
            "imaging_time_utc": props.get("datetime", ""),
            "platform_name": (props.get("platform") or "").upper(),
            "product_id": stac_item.id,
        },
        "CameraData": {
            "sensor": "C-SAR",
            "frequency_band": props.get("sar:frequency_band", "C"),
            "center_frequency_ghz": props.get("sar:center_frequency"),
            "product_type": props.get("sar:product_type", "SLC"),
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


def process_sentinel1_slc_data(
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

    logger.info(f"[Sentinel-1 SLC] Searching ({start_date.date()} → {end_date.date()})...")
    if acquisition_mode and acquisition_mode.lower() not in ("all", ""):
        logger.info(f"[Sentinel-1 SLC]   Filter: acquisition_mode={acquisition_mode}")
    if pass_direction and pass_direction.lower() not in ("both", ""):
        logger.info(f"[Sentinel-1 SLC]   Filter: pass_direction={pass_direction}")
    if relative_orbit is not None:
        logger.info(f"[Sentinel-1 SLC]   Filter: relative_orbit={relative_orbit}")
    if on_status_update:
        on_status_update("Searching for Sentinel-1 SLC scenes...")

    stac_items = _search_items(search_bbox, start_date, end_date, acquisition_mode, pass_direction, relative_orbit)
    if not stac_items:
        logger.info("[Sentinel-1 SLC] No items found.")
        return False, "No items found."

    total = len(stac_items)
    filters = []
    if acquisition_mode and acquisition_mode.lower() not in ("all", ""):
        filters.append(f"mode={acquisition_mode.upper()}")
    if pass_direction and pass_direction.lower() not in ("both", ""):
        filters.append(f"pass={pass_direction}")
    filter_str = f" [{', '.join(filters)}]" if filters else ""
    logger.info(f"[Sentinel-1 SLC] Found {total} scene(s){filter_str}")
    if on_progress_update:
        on_progress_update("image_complete", 0, total)

    config = load_config("config.yaml")
    partition_index = 0

    for i, stac_item in enumerate(stac_items):
        product_id = stac_item.id
        dt = stac_item.datetime
        date_str = dt.strftime("%Y-%m-%d") if dt else "unknown"

        mode = stac_item.properties.get("sar:instrument_mode", "?")
        orbit = stac_item.properties.get("sat:orbit_state", "?")
        logger.info(f"[Sentinel-1 SLC] Scene {i + 1}/{total}: {product_id}  [{date_str} | {mode} | {orbit}]")
        if on_status_update:
            on_status_update(f"Downloading scene {i + 1}/{total}: {product_id}")

        if max_partition_bytes is not None:
            current_partition_path = os.path.join(output_path, _partition_label(partition_index))
            os.makedirs(current_partition_path, exist_ok=True)
            base_path = current_partition_path
        else:
            base_path = output_path

        scene_dir = os.path.join(base_path, date_str, product_id)
        meas_dir  = os.path.join(scene_dir, "measurement")
        anno_dir  = os.path.join(scene_dir, "annotation")

        try:
            if download_func:
                download_func(config, stac_item, meas_dir, anno_dir)
            else:
                download_scene(config, stac_item, meas_dir, anno_dir)

            metadata = _build_metadata(stac_item, meas_dir)
            meta_path = os.path.join(scene_dir, f"{product_id}_MD.json")
            with open(meta_path, "w") as fh:
                json.dump(metadata, fh, indent=2)
            scene_mb = _get_folder_size_bytes(scene_dir) / (1024 ** 2)
            logger.info(f"[Sentinel-1 SLC]   Scene saved to {scene_dir} ({scene_mb:.1f} MB)")

        except Exception as exc:
            logger.error(f"[Sentinel-1 SLC]   ERROR on {product_id}: {exc} — skipping")
            if on_progress_update:
                on_progress_update("image_complete", i + 1, total)
            continue

        if max_partition_bytes is not None:
            partition_used_mb = _get_folder_size_bytes(current_partition_path) / (1024 ** 2)
            max_mb = max_partition_bytes / (1024 ** 2)
            logger.info(f"[Sentinel-1 SLC]   Partition {partition_index} usage: {partition_used_mb:.1f}/{max_mb:.1f} MB")
            if _get_folder_size_bytes(current_partition_path) > max_partition_bytes:
                logger.info(f"[Sentinel-1 SLC]   Partition {partition_index} full — rolling over to partition {partition_index + 1}")
                partition_index += 1
                new_scene_dir = os.path.join(
                    output_path, _partition_label(partition_index), date_str, product_id
                )
                os.makedirs(os.path.dirname(new_scene_dir), exist_ok=True)
                shutil.move(scene_dir, new_scene_dir)

        if on_progress_update:
            on_progress_update("image_complete", i + 1, total)

    total_mb = _get_folder_size_bytes(output_path) / (1024 ** 2)
    logger.info(f"[Sentinel-1 SLC] All {total} scene(s) processed. Total output size: {total_mb:.1f} MB → {output_path}")
    return True, "Sentinel-1 SLC download completed."
