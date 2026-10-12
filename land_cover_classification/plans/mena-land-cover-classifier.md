# Plan: MENA Sentinel-2 Land Cover Classifier

> Source PRD: `prd/mena-land-cover-classifier.md`

## Architectural decisions

Durable decisions that apply across all phases:

- **CLI commands**: `build-dataset`, `train`, `predict`, `evaluate`. All read one config file; a separate small "smoke" config (about 50 chips) exists for quick end-to-end runs.
- **Configuration**: a single config file holds the region extent, sub-regions, held-out country (Tunisia), chip size (256), chip counts per stratum, dates per chip, cloud thresholds, pixel caps, neighborhood windows, the user-file band layout (B02, B03, B04, B08, SCL) and random seeds.
- **Internal image format**: 4 reflectance bands (B02, B03, B04, B08) as float32 (DN/10000, minus the 1000 offset when the baseline is ≥ 04.00) plus a boolean validity mask. Only the image I/O layer knows about file formats. The feature module only ever sees this format.
- **Masking**: SCL values {0, 1, 3, 8, 9, 10} are invalid, and so is any pixel where all bands are 0. Snow (11) is classified, not masked.
- **Class codes**: 0 Other, 1 Agricultural, 2 Built-up, 3 Water, 255 no-data/cloud. WorldCover mapping: 40→1, 50→2, 80→3, all else→0.
- **Feature contract**: the feature module is a pure function with a versioned, ordered feature list and a declared halo size (the largest window radius). The dataset builder and the predictor both use it unchanged.
- **Pixel table**: Parquet with one row per sampled pixel. Feature columns are float16, `label` is uint8, and each row also carries `chip_id`, `scene_id`, `date`, `season`, `lon`, `lat`, `subregion`, `country`, `block_id`, `split`.
- **Model bundle**: one self-describing file of a few MB containing the LightGBM model, feature version and list, class mapping, band config, normalization rules and training metadata. Prediction needs nothing else.
- **Prediction outputs**: a uint8 class COG on exactly the input grid (CRS, transform, shape) with nodata=255 and an embedded color table, plus an optional 4-band uint8 probability COG (0–100).
- **External services**: only Microsoft Planetary Computer (STAC plus signed COG windowed reads) for Sentinel-2 L2A 2021 and ESA WorldCover 2021. No GEE. No imagery is ever persisted.
- **Stack**: Python 3.11, uv, rasterio, numpy, scipy.ndimage, lightgbm, pystac-client, planetary-computer, pyarrow, typer, pytest. CPU only, on Windows.
- **Testing**: each phase ships its own automated tests (story 67). Tests that need the network are marked so they can be skipped offline.

---

## Phase 1: Tracer bullet, tiny end-to-end run

**User stories**: 1, 3, 6, 7, 8, 17, 18, 21, 23, 24, 25, 31, 32, 33, 34, 42, 43, 44, 49, 66, 70

### What to build

The thinnest path through every layer. Set up an installable package (uv, pinned dependencies) with a config file and the band layout. Read a user GeoTIFF window into the internal format, applying the baseline offset from the `N0xxx` part of the filename, treating 0 as no-data, and masking SCL. Compute per-pixel spectral features only (NDVI, NDWI, brightness, visible ratios) with a version tag. Stream a handful of hard-coded chips from Planetary Computer (Sentinel-2 windows plus WorldCover reprojected with nearest-neighbor and mapped to 4 classes), drop masked pixels, and write a small Parquet table. Train LightGBM on it and save a bundle. Run `predict` single-pass on a cropped window of a sample TIFF and write a uint8 GeoTIFF on the input grid with 255 for masked pixels.

### Acceptance criteria

- [x] `uv sync` installs the package on Windows, and the CLI exposes `build-dataset`, `train` and `predict`
- [x] `build-dataset` with the tracer config streams a few chips from Planetary Computer using windowed reads only and writes a Parquet table. No chip imagery touches disk.
- [x] `train` produces a model bundle on CPU
- [x] `predict` on a crop of T36RXV writes an output with the same CRS, transform, width and height as the input, using codes 0–3 and 255
- [x] Tests cover the offset correction (N0512 → offset applied; pre-04.00 → not applied), the WorldCover → 4-class mapping, SCL and all-zero masking, and the spectral feature values on synthetic input
- [x] Planetary Computer scenes get the same offset correction, based on their item metadata

---

## Phase 2: Multi-scale neighborhood and texture features

**User stories**: 45, 46, 47, 48

### What to build

Extend the shared feature module with mask-aware neighborhood mean, standard deviation and range at 3/7/15/31-pixel windows over selected bands and indices, plus texture and edge-density measures. The module declares its halo size. Features are stored as float16 in the table, and the feature version is bumped. Rebuild the tracer dataset and model with the new features.

### Acceptance criteria

- [x] Neighborhood statistics ignore invalid pixels: a test shows a cloud or no-data region doesn't produce extreme values in adjacent valid pixels
- [x] Texture and edge-density features respond to synthetic structured patterns (a grid of edges) and stay low on flat patterns
- [x] The feature module exposes its halo size, and it equals the largest window radius
- [x] The Parquet feature columns are float16, and the feature list and version are recorded in the model bundle
- [x] The tracer pipeline still runs end to end with the new feature version

---

## Phase 3: Full-tile blocked predictor

**User stories**: 4, 5, 10, 11, 12, 13, 14, 15, 68

### What to build

Replace the single-pass prediction with blocked processing: 1024×1024 blocks plus the declared halo are read, normalized, featurized and predicted, then the halo is cropped away. Write the output as a tiled, deflate-compressed COG with an embedded color table and nodata=255. Add a progress bar, an explicit output path, and refusal to overwrite unless `--overwrite` is passed. No temporary imagery is written.

### Acceptance criteria

- [x] A test shows blocked prediction with overlap is pixel-identical to whole-image prediction on a synthetic image larger than one block
- [x] A full 10980×10980 tile (T36RXV) is classified on a laptop CPU with bounded peak memory
- [x] The output is a valid COG with a color table that opens styled in QGIS, and is a few MB in size
- [x] Prediction refuses to overwrite an existing output unless `--overwrite` is passed
- [x] A progress indicator shows block progress and the ETA
- [x] Nothing besides the final output file(s) is written to disk

---

## Phase 4: Input validation and safety checks

**User stories**: 16, 19, 20, 22, 54 (compatibility part), 69

### What to build

Harden the input path and the model-compatibility check. Validate band count, dtype and band order (using band descriptions where present) against the configured layout. Add an offset override (force on or off) for non-standard filenames. Warn when corrected reflectance falls outside a plausible range. Fail with a clear message when a file has no usable pixels. The predictor refuses a bundle whose feature version doesn't match the feature module.

### Acceptance criteria

- [x] Wrong band count, wrong dtype, or band descriptions that contradict the layout each fail with a specific error message
- [x] The offset override works both ways and takes precedence over the filename; a filename with no parseable baseline and no override gives a clear error or a documented default
- [x] Out-of-range reflectance (for example, an offset that was never applied) triggers a warning
- [x] An input that is fully masked fails with a clear "no usable pixels" error instead of writing an all-255 map
- [x] A test shows the predictor rejects a bundle whose feature version doesn't match

---

## Phase 5: Batch prediction

**User stories**: 2, 14

### What to build

Let `predict` accept a folder or glob of GeoTIFFs and an output folder. Each file is classified in turn with derived output names, using the same overwrite and validation rules. A bad file is reported without aborting the batch.

### Acceptance criteria

- [x] `predict` with a glob or folder classifies every match into the output folder
- [x] Existing outputs are skipped or refused unless `--overwrite` is passed
- [x] A failing file is reported, the rest still run, and the exit code shows partial failure

---

## Phase 6: MENA chip sampler

**User stories**: 26, 27, 28, 39, 50 (assignment), 51

### What to build

Generate a reproducible chip plan from a seed. Candidate locations fall inside the MENA extent, clipped to land (Turkey and Iran included, Sahel buffer to about 12°N). They are stratified by the configured sub-regions and biased toward chips rich in urban, cropland or water using WorldCover class fractions, while pure desert is downweighted. Each chip gets a 2° block ID, a 70/15/15 split by block, and a country, and every Tunisian chip is marked held out.

### Acceptance criteria

- [x] The same seed and config give an identical chip plan
- [x] Every chip lies on land inside the extent and carries a sub-region, country, block ID and split
- [x] All Tunisian chips are held out and appear in neither train nor validation
- [x] The plan's class-fraction summary shows that Built-up, Agricultural and Water are oversampled compared with uniform sampling
- [x] Per-sub-region chip counts match the configured strata

---

## Phase 7: Seasonal scene finder

**User stories**: 29, 30

### What to build

For each planned chip, query the Planetary Computer STAC for 2021 Sentinel-2 L2A scenes and pick 2–3 dates in different seasons. The cloud cover is measured over the chip footprint itself (from SCL), not taken from tile-level metadata. Chips with no qualifying scenes are reported.

### Acceptance criteria

- [x] Each chip gets 2–3 dates from distinct seasons wherever available
- [x] Selected scenes meet the per-chip cloud threshold computed from that chip's SCL
- [x] Chips with too few clear scenes are logged and counted in the build summary

---

## Phase 8: Robust dataset build

**User stories**: 35, 36, 37, 38, 40, 41

### What to build

Wire the sampler and scene finder into `build-dataset` at full scale. Apply per-class caps per chip and an overall cap, write every metadata column, retry transient network errors with backoff, and log and skip chips that keep failing. Keep a record of finished chips so an interrupted build resumes where it stopped. Chip and pixel counts are configurable, and the smoke config works. Print a summary at the end.

### Acceptance criteria

- [ ] Killing the build partway and rerunning it continues without reprocessing finished chips or duplicating rows
- [ ] Simulated transient errors are retried, and a chip that keeps failing is skipped and logged
- [ ] The final summary reports chips processed and skipped, plus pixels per class, per sub-region and per season
- [ ] The smoke config finishes end to end, and the full build stays near the 300 MB target
- [ ] Every row carries all the metadata columns defined in the schema

---

## Phase 9: Training protocol

**User stories**: 50, 52, 53, 54, 55, 56

### What to build

`train` uses the block-based splits (all dates of a chip in one split, Tunisia excluded), early-stops on validation, offers class weighting or balanced sampling, and is seeded. The saved bundle carries full training metadata.

### Acceptance criteria

- [ ] No chip appears in more than one split, and no Tunisian rows are used in training or validation
- [ ] Early stopping on the validation set is active and logged
- [ ] The class-weighting mode can be changed in the config
- [ ] Two runs with the same seed and data produce identical models
- [ ] The bundle is a few MB and includes the training metadata (data summary, parameters, seed, best iteration)

---

## Phase 10: Evaluation report

**User stories**: 57, 58, 59, 60, 62, 63, 64

### What to build

`evaluate` scores a bundle on the geographic test blocks and on held-out Tunisia, each reported separately. The report includes per-class precision, recall, F1 and IoU, macro-F1, confusion matrices, breakdowns by sub-region and season, feature importances, and pass/fail against the v1 targets. It is written as a readable report file.

### Acceptance criteria

- [ ] The report file has separate sections for the test blocks and for Tunisia
- [ ] Per-class P/R/F1/IoU, macro-F1 and confusion matrices are present
- [ ] Per-sub-region and per-season tables are present
- [ ] Feature importances are listed
- [ ] The targets (macro-F1 ≥ 0.75; Water ≥ 0.90; Agricultural ≥ 0.70; Built-up ≥ 0.50; Other ≥ 0.80) are shown with a pass or fail for each

---

## Phase 11: WorldCover expert validation points

**User stories**: 61

### What to build

Fetch the ESA WorldCover expert validation points inside MENA once and cache them as a small file. For each point, stream a matching 2021 clear-sky Sentinel-2 window, featurize it, predict, and add an independent scoring section to the evaluation report.

### Acceptance criteria

- [ ] The points are fetched once and cached, and later runs use the cache
- [ ] Only points inside the MENA extent are used, and their labels are mapped to the 4 classes
- [ ] The report has an expert-points section with the same metrics and the target check

---

## Phase 12: Probability raster

**User stories**: 9

### What to build

An optional `predict` flag also writes a 4-band uint8 (0–100) probability COG on the input grid, produced block by block alongside the class map.

### Acceptance criteria

- [ ] With the flag set, a 4-band probability COG is written on the same grid as the class map
- [ ] Masked pixels carry nodata, and valid pixels' values sum to about 100
- [ ] The argmax of the probabilities matches the class map
- [ ] Without the flag, no probability file is written

---

## Phase 13: v1 acceptance run

**User stories**: 65

### What to build

Run the full pipeline: full `build-dataset`, `train`, `evaluate` (test blocks, Tunisia, expert points), then classify T36RXV and T36SYB. Check the maps visually in QGIS and record the results against the targets. If Built-up versus bare soil is poor on T36RXV, write down adding B11 as the first follow-up.

### Acceptance criteria

- [ ] The full dataset, model and report all fit inside the roughly 1 GB disk budget
- [ ] The evaluation report meets the v1 targets, or the gaps are documented
- [ ] T36RXV and T36SYB are classified; T36SYB's swath edge shows as 255, and the class shares look plausible
- [ ] The visual check is recorded, including notes on Built-up versus bare soil
