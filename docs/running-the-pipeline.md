# Running the pipeline

All commands run from the project root with `uv run landcover <stage> ...`.
Every stage is idempotent: re-running skips outputs that already exist.

## 0. Setup (once)

```bash
uv sync
uv run pytest -q                 # sanity check, ~30 s
```

**CDSE S3 credentials** (only the `composite` stage needs them). Create S3 keys in your
Copernicus Data Space account, then either:

```bash
export CDSE_S3_ACCESS_KEY=...
export CDSE_S3_SECRET_KEY=...
```

or put a section in `~/.aws/credentials` and pass `--profile cdse` (or `CDSE_PROFILE=cdse`):

```ini
[cdse]
aws_access_key_id = ...
aws_secret_access_key = ...
```

**Locations:** artifacts (scenes, composites, labels, samples, ...) are stored where `storage.yaml`
says (`--storage PATH` or `LANDCOVER_STORAGE`; commands fail fast when neither is set). Raw band
downloads go to the always-local cache area. Trained runs are stored under the `runs` kind and predictions under `predictions`
(`predictions/<run_id>/...`). Wherever a command takes a run (`--run`, `--model-run`, `--refine-run`,
`--baseline`, `--parent-run`) pass its **run id** (e.g. `20260101T120000_ab12cd34`) or a full URI
(`s3://bucket/runs/<id>`). `LANDCOVER_DATA`, `LANDCOVER_V2_SAMPLES` and `LANDCOVER_RUNS` no longer exist.

**S3:** `configs/storage.s3.example.yaml` (all-local: `configs/storage.local.example.yaml`) places artifacts on S3 (any mix per kind is allowed, e.g. runs on
S3 and predictions local). Reads go through a local cache that is revalidated against the object's ETag, so a
stage re-run with `--force` on another machine is picked up automatically. Path inputs (`--area`,
`hand_labels.path`, `evaluation.test_set`, a `LANDCOVER_ESRI_URL` template) accept local paths or `s3://` URIs.

**Seasonal training composites (`configs/storage.seasonal-training.yaml`):** the seasonal stage-1 model trains on
the 2021 monthly composites that already exist in the sibling `landcover_usage` project (`data/composites`: 16 tiles
x 12 months of 2021, plus the Gaza window 36RXV for 2021-2022), so nothing is copied. This storage config points only
`composites` at that folder (`composites_src`, root `../../landcover_usage/data`, relative to the config file; edit it
if the project lives elsewhere). Every other kind, including `classmaps`, stays in gazit's own `data/` folder, so
nothing is ever written into `landcover_usage`. Verify the setup with

```
landcover check-composites -c configs/v1.yaml --storage configs/storage.seasonal-training.yaml
```

It confirms that the 52 phase composites (13 training tiles x the 4 months of their month set), the 36 holdout
composites (3 tiles x 12 months) and the 24 Gaza composites (36RXV, 2021 and 2022) resolve, lists any that are
missing, and exits 1 if there are any. The month-set assignment it uses is seeded by `sampling.seed` and balanced 5/4/4.

**WorldCover comparison (`worldcover-compare`):** an out-of-sample check of any class map (single-image, seasonal or
refined) against ESA WorldCover 2021:

```
landcover worldcover-compare --classmap Gaza_Strip_202201_class.tif [--baseline Gaza_Strip_202201_single_class.tif] --out-dir out/
```

Class codes are read from the map's sidecar `<name>.json` (`classes`, `nodata`, `builtup_codes`; codes 2, 4 and 5 count as
built-up in refined maps); a plain map without one is read with the default codes 0-3 and a warning. WorldCover is read
only over the map's extent (every 3 degree cell it touches) and resampled nearest-neighbour onto the map's grid. The
report (`worldcover_compare.json` and `.md`, also printed) gives, per WorldCover class, the share of its pixels predicted
as each project class, and the headline shrub / grass / bare / built-up -> agricultural shares. Cropland and tree count
together as the agricultural reference (orchards are agricultural). With `--baseline` it shows both maps side by side and
the change. On the Gaza 2020-01 map it gives shrub 54.6%, grass 56.7%, bare 18.8%, built 6.3%.

**Class map store (`classmaps`):** finished months of `landcover mosaic --classify` are kept in a shared
store so the same polygon, month and model is never classified twice. A `storage.yaml` that does not list
`classmaps` resolves it to the `composites` backend under a `classmaps` path; an explicit entry wins (the example
configs list it). Entries live at `<aoi hash>/v<CLASSMAP_VERSION>/<model key>/`, where the hash is a content hash of
the exact polygon (ring direction and start vertex do not matter, the area name does not count), and the model key is the
stage-1 run id, or `<stage-1>__<refine>` for refined runs, with `__urban-greenery-v<rule version>` appended when the urban
greenery cleanup was requested. Each area folder also holds `aoi.geojson`. A month is
complete only when its `YYYYMM.stats.json` exists (it is written last, every file atomically), so a crash never
leaves a reusable half-map. There is no eviction: delete an area's or model's folder by hand to purge it. Bump
`CLASSMAP_VERSION` (in `classify_month.py`) on any change that affects output pixels; old entries are then
simply never matched. Maps from before the store existed are not imported.

**Run ids** are claimed atomically with a put-if-absent marker object (`<run>/.claim`), so concurrent
trainings never share a run (collisions get a `_1`, `_2`, ... suffix). The storage backend must support
conditional writes; allocation fails loudly otherwise. A run's `manifest.json` is written last, and
manifests refer to other runs by id (never by path).

**Migrating from the old path-based layout** (moving data, runs and jobs, removed env vars, CDSE key
rotation): see [`docs/migration.md`](migration.md). Example configs: `configs/storage.local.example.yaml`
and `configs/storage.s3.example.yaml`.

**Config:** `configs/v1.yaml` defines everything (tiles, year, classes, features, sampling,
model). Pass it with `-c`. `--tiles` defaults to the 13 training tiles (the 3 held-out tiles
for `evaluate`). `--year` defaults to the config year. Add `-v` for debug logging.

## 1. Try one tile first

Strongly recommended before the full run:

```bash
C=configs/v1.yaml
uv run landcover search    -c $C -t 36RUV
uv run landcover composite -c $C -t 36RUV -m 3        # March only
uv run landcover composite -c $C -t 36RUV -m 3 --window 4000 4000 1024 1024   # downloads the whole scenes, saves only that 10 m pixel window (…_win….tif)
```

Check `data/composites/36RUV/36RUV_202103.tif` (7 bands) and its `.stats.json` in QGIS.

## 2. Imagery

V1 builds one tile-month at a time, using four Copernicus file downloads and four lossless
GeoTIFF encoding threads by default. For a smaller machine or shared Copernicus account,
use `--download-workers 1 --cog-threads 1` on `landcover composite`. The download limit is
shared across runs using the same account.

```bash
uv run landcover search    -c $C --tiles 36RUV 36SXA ...   # scene tables -> data/scenes/
uv run landcover composite -c $C                           # 12 months x 13 training tiles
```

- Also run `search` and `composite` for the **held-out tiles** (40RCN 39SWS 37SDB): `predict`
  and `evaluate` need their composites.
- Raw bands are deleted after each composite (`--keep-raw` to keep). Interrupted runs resume.
- Composites (~75 GB for the training set) are kept permanently.
- Look at `data/composites/<tile>/*.stats.json` for months with many fallback/nodata pixels.
- Subset months with `-m 1 2 3`. `--force` is only for `search`/`labels`.

## 3. Labels

```bash
uv run landcover labels -c $C            # needs the tile's composites (for the grid)
```

Fetches WorldCover 2021 and Esri LULC 2021 and writes, under `data/labels/<tile>/`, the
consensus label raster, the original-codes stack and the hand-label id raster.
(Esri LULC is read from Planetary Computer storage with a free anonymous token fetched automatically. `LANDCOVER_ESRI_URL` can override the URL template, e.g. a local copy.)

**Hand labels (optional but recommended before the final model):** a GeoJSON in WGS84 with
`id` (unique positive integer) and `kind` (`greenhouse` or `orchard`) properties. Set in the config:

```yaml
hand_labels:
  path: data/hand_labels/hand_labels.geojson
```

Re-run `labels`; it rebuilds automatically when this file or label settings change.
Trees near cropland/built-up are excluded from "other" via `agri_context.radius_m`.

## 4. Sampling

```bash
uv run landcover sample -c $C            # -> data/samples/samples_<year>_<key>.parquet
```

Seeded (`sampling.seed`), `per_class_per_tile` pixels per class per tile.

## 5. Training

```bash
uv run landcover train -c $C
```

Leave-one-tile-out CV, optional Optuna tuning (`model.tuning.n_trials`, 0 disables;
set `model.backend: xgboost` to switch library). Writes a new directory
`runs/<timestamp>_<confighash>` (in the `runs` location) with `model`, `manifest.json`, `cv_metrics.json`, feature
importance (and `tuning_trials.json`). To compare with an earlier run (e.g. before/after hand labels):

```bash
uv run landcover train -c $C --baseline <old_run_id>    # writes comparison.json
```

## 6. Prediction

```bash
RUN=<run_id>
uv run landcover predict -c $C --run $RUN -t 40RCN 39SWS 37SDB --confidence margin
```

Outputs in `predictions/$RUN/`: `<tile>_<year>_class.tif` (0 water, 1 agricultural,
2 human-made, 3 other, 255 nodata; colormap embedded), `_proba.tif` (4 bands, 0-100) and
optionally `_confidence.tif` (`max` or `margin`). Works on any tile that has 12 composites.
Options: `--workers N`, `--force`. A killed run resumes from the finished 2048 px blocks.
It refuses to run if the config's features don't match the run's manifest.

## 7. Evaluation

```bash
uv run landcover evaluate -c $C --run $RUN        # defaults to the 3 held-out tiles
```

Needs predictions for those tiles. For the independent test set, create a GeoJSON
(WGS84, `id` + `class` = water | agricultural | human_made | other; **must not** be the
training hand-label file) and set:

```yaml
evaluation:
  test_set: data/hand_labels/test_set.geojson
```

Report: `$RUN/evaluation/report.md` (and `.json`): per-tile and aggregate P/R/F1,
confusion matrices, area-weighted accuracy, independent-set metrics (separate from the
WorldCover/Esri agreement), and model vs. WorldCover/Esri comparison.

## Recommended order for the first full run

1. `search` + `composite` for one tile/month -> inspect.
2. `search` + `composite` for all 16 tiles (long; resumable; run overnight).
3. `labels` for all 16 tiles; prepare hand labels and the test set meanwhile.
4. `sample` -> `train` (v0, no hand labels) -> note CV metrics.
5. Add hand labels -> `labels` -> `sample` -> `train --baseline <v0 run>`.
6. `predict` on held-out tiles -> `evaluate`.

## Troubleshooting

- `no credentials`: set the env vars or `--profile`.
- `no composite for <tile>; run composite first`: `labels` needs at least one composite for the grid.
- `features do not match model manifest`: the config's `features.groups` differs from the run's; use the config the run was trained with.
- `held-out tiles present in training samples`: `sample` was run with held-out tiles; re-run it on the training tiles only.

## Classifying months and the class map store

```bash
uv run landcover mosaic -c configs/v1.yaml --area my_area.geojson --to 2026-10 --name my_area \
    --classify --model-run <RUN> --model-config configs/v2.yaml [--refine-run <RUN> --builtup-config ...]
```

With `--classify`, each month is first looked up in the class map store (see **Locations** above) under the
exact `--model-run` / `--refine-run` given. A hit copies the files into the results folder as
`<name>_YYYYMM_*` without mosaicking or predicting, and the log names the store entry; a miss classifies as
usual and publishes the cropped class map, quality raster, Sentinel preview, stats (and refined-class manifest) to the store.

- `--no-reuse`: skip the lookup, always classify, and overwrite the store entry (also repairs a bad entry).
- `--no-publish`: still reuse from the store, but never write to it. The UI job runner passes it for months where
  a tile had no scenes, so a partial map never lands in the store. Standalone runs publish by default.

The UI job runner does the same lookup **before downloading anything** for a month, with the job's pinned model.
On a hit the month is copied into the job's results folder and marked `done` with `reused: true` (shown as a
"reused" tag on the month row); no composites are built or cleaned up, and the job log names the store entry.
A miss, or a damaged entry (stats without rasters), runs the month as usual.

The plan preview and job creation check the store the same way (latest model, its refinement when it has one): months
with a complete entry are `reused: true` in `/api/plan`, their composites drop out of `to_build`, the confirmation
prompt and the credentials check, and the summary carries `months` and `reused_months`. The plan is a preview; the
runner decides again when it runs.

## Compare a class map with Sentinel-2 imagery

Open a completed result and toggle **Sentinel-2** in the viewer. Use **Class layer** opacity or toggle **Classes**
to compare predictions with the natural-colour monthly composite underneath. A composite can use different
acquisition dates across the area; click the map to see the date and clean/fallback quality of the preview pixel.
This is a visual spot check, not an accuracy score.

For yearly v1 results the image starts at the end of the rolling window. Use **Sentinel input month** to inspect
other inputs without changing the predicted class map. Newly classified months save an end-month preview (up to
2048 pixels on its long side) alongside the result, and that preview is copied when the result is reused.
Imagery for older results and other months in the yearly window can be reconstructed when the required
cached tile composites still exist. Such images
are labeled as reconstructed, since the current composites may differ from the original inputs. If composites
are missing, imagery is unavailable for that month; the viewer never substitutes a different month. Enable
**Keep composites** on jobs when you need the earlier inputs to remain available.

## Seasonal jobs (anchor + lag composites)

A seasonal stage-1 run (`kind: seasonal`) classifies month M from M and the composites 3, 6 and 9 months earlier
(its `lag_offsets`). The UI offers a seasonal run as a model only after it passed acceptance (`acceptance.pass` in its
`comparison.json`); otherwise jobs keep using the newest single-image run. The form lists every offered model with its kind (single
image / seasonal with its lags) and defaults to the newest; the choice is sent as `model` (a run id; an unknown id is
422) to `/api/plan` and `/api/jobs`, and the model's own newest stage-2 child is its refinement. Seasonal maps use the
same colour map and legend as single-image ones. For a seasonal model:

- **Plan** (`/api/plan` when the chosen model is seasonal): every past month also lists its lag composites. Each
  tile-month appears once however many months need it (`roles`: `anchor` / `lag`, `needed_by`); `lag_months` are the
  months that are lags only. The preview shows them as slim cells and counts lag composites cached / to build / reused.
- **Fetch order**: a lag is reused when cached, else built. A month with no scenes falls back to M-k-1, then M-k+1; if
  none works the month fails with `no usable lag composite for M-k (...)`. A month with no anchor scenes is skipped
  before any lag is fetched. The lags used are recorded per month (`lags`) and in the map's `.json` (`lag_months`).
- **Cleanup** ("don't keep composites"): a composite is deleted only when no month still to run needs it (as anchor, lag
  or lag fallback). Lag composites that existed before the job and are not one of its months are never deleted.
- **Class map store**: keyed by run id, so a seasonal and a single-image map of one month never reuse each other.
- `mosaic --classify --lag-months YYYYMM YYYYMM YYYYMM` classifies one month with the given lags (offset order).

Single-image jobs are unchanged. Set `LANDCOVER_SEASONAL_CONFIG` to override `v2/configs/seasonal.yaml`.

## Yearly v1 model in the UI

Select a yearly model in **Model & access**, draw or upload an area, and choose a period and cadence. Each selected
month is the end of a rolling 12-month window: for March 2022 the inputs are April 2021 through March 2022. This
produces a separate 12-month classification for each selected end month; it is not a classification of that month
alone. Months are supplied to the v1 feature calculation in calendar-month order, as in the tile predictor.
The UI schedule starts at the chosen start month (default January 2020) and steps by the cadence, so with **Yearly**
and the default start each end month is a January, and a January 2022 result covers February 2021 through January
2022, not the 2022 calendar year. For calendar-year results, start in December: December 2021, December 2022, ...

The plan lists all required tile-month composites, including overlapping windows only once. The existing CDSE
credentials and local or configured artifact storage are used. A yearly job needs all twelve composites for every
selected tile; if imagery is unavailable for any one of them the result fails with the missing month and tile rather
than substituting a different month. Plan for substantial download time, disk space and memory.

Completed maps are clipped to the polygon and can be viewed alongside the other UI results. Their quality and
acquisition-date layers describe the **end month only**, not the entire 12-month window. The job reuses cached
composites and finished maps; cleanup keeps composites needed by later results, and retains pre-existing
window-only composites. Enable keeping composites when they are needed after the job. The model's matching v1
config is selected with `LANDCOVER_CONFIG` (default `configs/v1.yaml`); the model must match its configured features
and class codes. Stage-2 refinement is not applied to v1.
V1 predicts `human_made` as one class; it does not split buildings from other human-made areas. When comparing
v1 to a model whose UI hides `human_made`, that class is excluded from both sides of the comparison.

### Urban greenery as landscape (optional)

V1's `agricultural` class also covers irrigated parks, lawns and other urban greenery. Tick **Treat urban greenery
as landscape** (shown for yearly models) or pass `--urban-greenery` to `landcover mosaic --classify --model-kind
yearly` to also write `<name>_YYYYMM_urban_class.tif` next to each class map. The plain class map is not changed.
In the cleaned map an agricultural patch becomes `other` when:

1. all of it lies inside the city envelope: v1 `human_made` pixels with gaps of up to about 300 m between
   built-up areas closed (a 150 m closing) and enclosed holes filled; and
2. fewer than half of its pixels show a cultivation event in the 12-month window: NDVI at or below 0.20 in one
   valid month and at or above 0.45 in another.

Connected agriculture often merges fields, orchards and lawns into one large patch, so inside a patch that would
be relabelled a pixel still stays agricultural when at least half of the agricultural pixels in the 50 m square
around it show a cultivation event. Such kept groups smaller than 0.1 ha are relabelled anyway.

Patches that reach outside the envelope stay agricultural. The rule needs no training or external labels, and is
recomputed from each window's own map and imagery, so it follows land-use change. By design, it also relabels
orchards and other farms inside towns unless they were visibly worked that year. It sees the polygon plus 1 km
around it, so draw the polygon around the whole town for the best envelope; a patch that touches the edge of
that analysed area is left unchanged. Months with the cleanup use their own class map store entries
(`<run>__urban-greenery-v2`), so they never reuse, or are reused as, plain results. Each cleaned map has a
`_urban_class.json` sidecar and the month's stats record the settings and the number of relabelled pixels. In
the Jobs tab, **View cleaned map** opens the cleaned maps.

## Area-of-interest plan (`mosaic --plan`)

```bash
uv run landcover mosaic -c configs/v1.yaml --area my_area.geojson --every 6 --to 2026-10 --name my_area --plan
```

`--every {1,6,12}` sets the cadence: every month (default), every 6 months (January and July) or
yearly (January). `--from` is optional and defaults to 2020-01, so every plan starts in January 2020;
months are sampled forward from it in steps of `--every`. `--to` is the end month (`YYYY-MM`, a full date
is rounded to its month) and acts as a cutoff: it is built only if it falls on the schedule
(`--every 6 --to 2026-10` ends in July 2026). An end before the first sample gives an empty plan with a warning.
Each sampled month is an ordinary single-month composite, so cadences share cached composites.

Prints JSON: the minimal covering tile set (other overlapping tiles under `redundant`), the month
plan grouped by year, the target UTM projection, and a tile-by-month table marked `cached` or
`to_download` (months in the future are flagged). Warnings go to stderr and into the JSON.
The map overlay, API planner and mosaic use `src/landcover/data/tile_grid.geojson`. The grid omits
tiles with no positive-area overlap with the project's OSM land mask (`data/land/land.parquet`).
It also omits a tile if all its mapped land is covered by the remaining tiles. Smaller land
patches are considered first, and each removal is checked against the tiles still available.
This keeps unique coastal and island coverage even when it occupies a tiny fraction of a tile.
A request outside the supported grid cannot start a job. Existing imagery and results are not deleted.

Regenerate both shipped grids from ESA's tiling-grid KML (or re-filter an existing GeoJSON):

```bash
uv run python scripts/make_tile_grid.py GRID.zip
uv run python scripts/make_tile_grid.py GRID.zip --out v3/src/landcover_v3/data/tile_grid.geojson
```

For a different region, use `--bbox` with KML input and `--land-mask` pointing to an OSM mask whose
`.json` extent covers the resulting footprints in full.
