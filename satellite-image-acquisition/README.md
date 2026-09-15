# SENTINEL — Satellite Image Acquisition

A Flask-based web UI for downloading satellite imagery from multiple sources over a user-defined area and date range.

## Features

- Interactive map for drawing bounding boxes and selecting MGRS tiles
- Three imagery processors running in parallel, each with live progress tracking
- One-time and recurring scheduled download jobs
- Date range partitioning to split large requests into smaller chunks
- Cloud cover filtering for Sentinel-2

## Processors

| Processor | Source | Product | Output |
|-----------|--------|---------|--------|
| **DNB** | NASA LAADS / LANCE | VIIRS VNP46A2 (nighttime lights) | GeoTIFF with SFAC calibration applied |
| **Sentinel-2** | Copernicus Data Space | Sentinel-2 L2A | GeoTIFF (B02, B03, B04, B08 at 10 m) |
| **SWIR** | NASA LAADS | VIIRS VNP02/VNP03 (short-wave IR) | GeoTIFF |
| **Sentinel-1 GRD** | Copernicus Data Space | Sentinel-1 SAR GRD | GeoTIFF (measurement + annotation XML) |
| **Sentinel-1 SLC** | Copernicus Data Space | Sentinel-1 SAR SLC | GeoTIFF (measurement + annotation XML) |

Output files are organized into `<output_folder>/dnb/`, `/sentinel/`, `/swir/`, `/sentinel1_grd/`, and `/sentinel1_slc/` subfolders.

## Requirements

- Python 3.10+
- Dependencies listed in [`requirements.txt`](requirements.txt)

## Setup

1. Create a `.env` file in the project root with your NASA Earthdata token:
   ```
   EARTHDATA_TOKEN=your_token_here
   ```
   You can obtain a token from [urs.earthdata.nasa.gov](https://urs.earthdata.nasa.gov).

2. Run the app:
   ```bash
   python app.py
   ```
   On first run, `app.py` automatically creates a `.venv` and installs all dependencies before launching.

The app opens at `http://localhost:5432` in your default browser.

## Configuration

Edit [`config.yaml`](config.yaml) to change catalog endpoints, collection names, S3 credentials, and other defaults.

> **Note:** Do not commit real credentials to version control. Move secrets to environment variables or a local config file that is gitignored.

## Project Structure

```
app.py                  # Flask app, venv bootstrap, and download orchestration
config.yaml             # Catalog URLs, collection IDs, S3 config
requirements.txt        # Python dependencies
processors/
  dnb_processor.py           # VIIRS nighttime lights downloader + SFAC calibration
  sentinel_processor.py      # Sentinel-2 downloader via Copernicus S3
  swir_processor.py          # VIIRS SWIR downloader
  sentinel1_grd_processor.py # Sentinel-1 GRD downloader via Copernicus S3
  sentinel1_slc_processor.py # Sentinel-1 SLC downloader via Copernicus S3
  sfac.py                    # Scale Factor Adjustment Coefficients processing
utils/
  config.py             # Config loader
  data_fetcher.py       # STAC client abstraction (CMR, Copernicus)
  s3_connector.py       # S3 connector for Copernicus Data Space
  image_converter.py    # Raster conversion helpers
  scheduler.py          # One-time and recurring job scheduler
templates/
  index.html            # Single-page web UI
```

## Scheduler

Jobs can be scheduled from the UI with:
- **Once** — run at a specific date and time
- **Recurring** — run every N days/weeks from a start date

Active and past jobs are listed in the scheduler panel. Any job can be re-triggered on demand.

## Debug Mode

Set `debug: true` in `config.yaml` to allow scheduling jobs with past start dates (useful for backfill testing). Deduplication is handled by the processors so re-downloading is safe.
