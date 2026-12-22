# v3 — self-contained one-stage land-cover pipeline

Its own uv project (`v3/pyproject.toml`, `v3/uv.lock`), package `landcover_v3`, CLI `landcover-v3`. It imports nothing
from `landcover`, `landcover_v2` or `landcover_ui` (enforced by `tests/test_import_boundary.py`), so those can be deleted
by removing folders. Tracks PRD #66; this is slice #67 (composites).

## Run (from the repo root)

```bash
v3/run.sh composites build                       # all 17 tiles x Dec 2025 - Nov 2026; restartable, idempotent
v3/run.sh composites build --tile 36RUV --month 2026-01
v3/run.sh composites check                       # lists missing / invalid tile-months, exit 1 if any
v3/run.sh --storage v3/configs/storage.minio.example.yaml composites check
```

Needs `CDSE_S3_ACCESS_KEY` / `CDSE_S3_SECRET_KEY` (env or `.env`) for `build`. Tests: `cd v3 && uv run pytest`.

The v3 tile picker, API, and config validation use the shipped land tile grid. Sea-only tiles and
tiles whose mapped land is fully covered by the retained tiles are unavailable, including in the
class-map picker. Remove these tiles from custom v3 configs. See
[grid regeneration](../docs/running-the-pipeline.md#area-of-interest-plan-mosaic---plan).

## Storage

Same config format as v1/v2 (named backends, per-artifact routing, local cache), with v3's own artifact kinds.
Select with `--storage PATH` or `LANDCOVER_V3_STORAGE` (v1/v2's `LANDCOVER_STORAGE` is ignored). With neither, everything
is local under `v3/data` (raw downloads and cache under `v3/.cache/landcover_v3`). S3/MinIO credentials come from
`LANDCOVER_S3_ACCESS_KEY` / `LANDCOVER_S3_SECRET_KEY` in `.env`, as before. v3 refuses a storage root inside gazit's
`data` folder or `landcover_usage`.

## Composites

Same scene search, SCL masking (bad classes, dilation) and 7-band int16 COG output as v1/v2
(`<tile>/<tile>_YYYYMM.tif` + `.stats.json`); `configs/v3.yaml` sets the tiles and the 12-month window.
`check` validates band count, dtype and band names for composites on local storage; for composites on object storage it
checks existence, size and the stats sidecar (it does not download them).

### SCL water-share sidecar

Each build also writes `<tile>/<tile>_YYYYMM.water.tif` (2 float32 bands on the composite's 10 m grid):
`water_share` = share of valid observations with SCL = 6 (NaN where there is none) and `valid_obs` = the count of valid
observations. "Valid" uses the compositor's own mask (bad classes + dilated cloud). It is computed from the SCLs already
loaded for the composite, so there are no extra downloads, and the composite itself is unchanged. `check` reports tile-months
without (or with a malformed) sidecar; a composite lacking its sidecar is rebuilt by `composites build` (identical output)
to backfill it.

## OSM labels (slices #70 buildings, #71 other_human_made, #72 agricultural, #73 water, #74 other)

```bash
v3/run.sh osm fetch                  # download + pin the Geofabrik extracts of configs/v3.yaml (osm.date, osm.regions)
v3/run.sh labels build               # per tile: label raster + meta + preview (needs a composite for the tile grid)
v3/run.sh labels build --tile 36SYC --force
v3/run.sh labels report              # labels/report/label_report.{json,md} + previews of the most class-diverse windows
```

`osm fetch` downloads each dated extract (`<region>-261201.osm.pbf`) once, verifies it against Geofabrik's published
md5 and records date, URL, size and sha256 in `osm/extracts/<name>-<date>.osm.json`; re-running downloads nothing.
Buildings (`building=*` except `no`, `ruins`, `construction`) are parsed once per extract for all tiles still
uncached and stored per tile in `osm/features/<tile>/buildings-<key>.json` (key = extracts' region/date/sha256 and the
exclusion list), so rebuilding labels never re-parses an extract.

`labels/<tile>/<tile>_labels.tif`: band 1 = class (`2` building where footprint coverage >= `min_coverage` = 0.5,
measured on a 4x4 supersample per pixel; `254` partial: 0 < coverage < 0.5, not trained but scored by argmax; `255`
unlabelled), band 2 = building coverage in percent; the label fingerprint (rules + extract date and checksum) is in the
raster tags and `.json`, and a tile is rebuilt when it changes. `.preview.png` shows true colour with buildings in red.

### other_human_made (class 3)

Configured under `labels.other_human_made` (all of it is in the label fingerprint): `line_widths_m` (`tag=value` -> full
width in metres; ways are buffered by half of it with flat caps: highways per class, rail 6 m, runway 45 m, taxiway 20 m;
unlisted classes such as track/path/footway are not labelled), `area_tags` (aeroway runway/taxiway/apron, amenity=parking,
landuse industrial/commercial/retail/construction/quarry/landfill/railway, power plant/substation/generator,
man_made works etc.), `exclude_tags` (landuse residential/cemetery/military, aeroway=aerodrome, amenity=grave_yard,
leisure=pitch, military=*: an element carrying one of these never produces the class), `skip_tunnels`, `min_coverage`
(0.5) and `supersample` (4). Features are cached per tile in `osm/features/<tile>/other_human_made-<key>.json` (one extra
pass per extract). Precedence in band 1: building > other_human_made > partial (`254`: any coverage > 0 but below its
threshold) > unlabelled. Band 3 is the other_human_made coverage in percent; the preview shows it in orange.

### agricultural (class 1)

Configured under `labels.agricultural` (all of it is in the label fingerprint): `tags` (`landuse` farmland, orchard,
vineyard, greenhouse_horticulture, plant_nursery, allotments; orchards are agricultural by decision, while meadow, grass,
farmyard and any other unlisted value never produce the class), `min_coverage` (0.5) and `supersample` (4). Features are
cached per tile in `osm/features/<tile>/agricultural-<key>.json`. Precedence in band 1: building > other_human_made >
agricultural > partial > unlabelled. Band 4 is the agricultural coverage in percent; the preview shows it in green.

### water (class 0): monthly overlay

Configured under `labels.water` (all of it is in the label fingerprint). OSM water = areas tagged `natural=water|bay`,
`waterway=riverbank`, `landuse=reservoir`, minus `exclude_tags` (`water=intermittent|seasonal|wastewater|salt_pool|basin`,
`intermittent=yes`, `seasonal=*`), plus the **sea**: the footprint is split along the extract's `natural=coastline` ways
and the parts on their right-hand side are sea. A tile the coastline does not cross has no sea. Band 5 of the static label
raster is the OSM water/sea coverage in percent (a pixel is OSM water at >= `min_coverage`); it is the only water data stored
with the labels, next to the per-month SCL sidecars.

`landcover_v3.water.monthly_labels(cfg, tile, year, month)` applies the table when labels are read (nothing per month is
stored), first match wins: fewer than `min_valid_obs` (3) valid SCL observations -> unlabelled; OSM water and SCL share
>= `water_min_share` (0.5) -> water (0); other OSM water (share <= `dry_max_share` 0.1 or in between) -> unlabelled; no OSM
water and share >= `scl_only_min_share` (0.7) -> unlabelled; else the static class.

A tile whose footprint is not inside the union of the extracts' header bounding boxes fails (`TileOutsideCoverage`;
`labels build` reports it and continues) instead of guessing its sea.

### other (class 4)

Configured under `labels.other` (all of it is in the label fingerprint): `tags` (positive natural / semi-natural areas:
natural scrub, heath, grassland, bare_rock, sand, scree, wood; landuse meadow, grass, forest; leisure=nature_reserve;
boundary protected_area, national_park), `exclude_tags` (natural wetland/beach/mud, landuse=salt_pond, wetland=*, salt=yes:
these areas are cut out of 'other' even inside a reserve), `clearance_m` (20), `min_coverage` (0.5) and `supersample` (4).
Untagged pixels stay unlabelled (`255`; there is no 'other' fallback). 'Other' coverage is zeroed for any pixel within
`clearance_m` of a building, other_human_made or agricultural area. Final precedence: water (monthly overlay) > building >
other_human_made > agricultural > other > partial > unlabelled. Band 6 is the other coverage in percent (after exclusion
and clearance); the preview shows it in olive. Features are cached per tile in `osm/features/<tile>/other-<key>.json`
(the key ignores `clearance_m`). The static raster plus the monthly water overlay feed every mode.

## Label coverage report

`labels report [--tile T ...]` reads the built label rasters and writes `labels/report/label_report.json` (machine
readable) and `label_report.md` (also printed): per tile the pixel count of each class, the partial and unlabelled
shares, the label fingerprint, the pinned OSM extracts, the thresholds, and the monthly water counts. Tiles whose
label raster is missing or stale are listed as such and make the command exit 1.

`labels.min_class_pixels` (default 1000) is applied per tile and class. Water counts as its peak monthly pixel count
(OSM water pixels if no SCL sidecar exists yet). A class below it is excluded from a training tile's samples
(`training_samples_from` lists the rest) and reported as INSUFFICIENT for a holdout tile.

Previews (`labels/report/<tile>/<tile>_window<N>.png`): the `report.preview_windows` windows of `report.window_px`
pixels with the highest class diversity (entropy of the labelled classes x labelled share), each as four panels:
imagery | labels over imagery | coverage fractions | SCL water share (first window month with a composite).

## Seasonal mode (`--mode seasonal`)

Features of the map for month M: the single features of the anchor composite, 9 point features (B02, B03, B04, B08,
B11, NDVI, NDWI, MNDWI, NDBI) from each of the composites of M-3, M-6 and M-9 (`lag{k}_*`), mean/std/min/max of NDVI
and NDBI over the four months (`*_4`), and two NDVI anchor-minus-lag deltas (`ndvi_delta_lag3`, `ndvi_delta_lag6`).
A missing or invalid lag pixel is NaN; a missing anchor pixel is nodata.

* **Training** uses the same sampled rows as single (`sample` writes `single.parquet` and `seasonal.parquet`). Lags
  wrap cyclically inside the window (anchor 2026-01 in Dec 2025..Nov 2026 -> 2026-10, 2026-07, 2026-04). Each row and
  lag is blanked with probability `model.lag_dropout` (default 0.12, seeded; recorded in the run manifest as
  `lag_dropout`) and the derived columns are recomputed.
* **Inference** on a real date uses the real lag composites (`2026-02` -> 2025-11, 2025-08, 2025-05). A missing lag
  falls back to M-k-1, then M-k+1, then NaN. The months used are written to the GeoTIFF tag `lags` and to a sidecar
  `predictions/<run>/<tile>/<tile>_<YYYYMM>.json`.

Existing sample sets (key changed with the new feature set) are rebuilt by `sample`.

## Yearly mode (`--mode yearly`)

Features of the map for month M: the single features of the anchor composite plus, over the rolling 12-month stack
M-11..M, `n_valid12` (months with a valid pixel), mean/std/min/max of NDVI, NDBI and MNDWI (`*_12`), and NDVI
seasonality: amplitude (`ndvi_amp12` = max - min), `ndvi_peak_month` (calendar month of the maximum) and a
least-squares first-harmonic fit over the calendar months (`ndvi_h1_amp`, `ndvi_h1_cos`, `ndvi_h1_sin`).

* **Nodata** where the anchor is invalid or fewer than `model.min_valid_months` (default 6) of the 12 months are valid
  (a missing composite counts as invalid).
* **Training** uses the same sampled rows as single (`sample` also writes `yearly.parquet`). The stack is the window's
  months in order ending at M, wrapping cyclically inside the window (anchor 2026-01 in Dec 2025..Nov 2026 ->
  2025-12 .. 2026-01 rotated). Rows below the minimum are not trained on; the manifest records `min_valid_months` and
  `n_train_rows`.
* **Inference** uses the real months M-11..M. The months found are written to the GeoTIFF tag `months_used` and to the
  sidecar `predictions/<run>/<tile>/<tile>_<YYYYMM>.json` (`months_used`, `months_missing`).

Existing sample sets (key changed with the new feature set) are rebuilt by `sample`.

## UI (slice #86)

`v3/run-ui.sh [--port 8766] [--open]` starts the v3 UI (package `landcover_v3_ui`, needs `uv sync --project v3 --group ui`).
It lists the maps under `predictions/<run>/<tile>/<tile>_YYYYMM.tif`, overlays the selected one on the basemap
(`configs/basemaps.json`) in the 5 class colours (water, agricultural, building, other_human_made, other), with a legend
whose checkboxes hide classes, and names the class under a click. It imports only `landcover_v3`
(covered by `tests/test_import_boundary.py`); the old UI is untouched. AOI planning, statistics and exports of the old
UI are not ported yet.

### Mode selector and job planner (slice #87)

The side panel picks a model type (single / seasonal / yearly), a model of that type (`runs/*/manifest.json`), a tile and a
month. `landcover_v3.plan.plan_job` lists the composites the mode needs (M; M, M-3, M-6, M-9; M-11..M) and which of them
to build (a missing composite or SCL water sidecar). A seasonal lag whose month is missing but whose neighbour (M-k-1,
then M-k+1) exists uses the neighbour; with none nearby it is built, and if that month has no scenes the runner builds
M-k-1, then M-k+1. If the class map of that run, tile and month already exists it is reused and nothing is built.
API: `GET /api/modes`, `/api/models?mode=`, `POST /api/plan`, `POST /api/jobs`, `GET /api/jobs/<id>`. Jobs run one at a
time; building needs the CDSE credentials of `composites build`. `LANDCOVER_V3_CONFIG` selects the config. There is no
refine / parent-model control.
