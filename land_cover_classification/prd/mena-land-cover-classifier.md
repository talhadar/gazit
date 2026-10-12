# PRD: MENA Sentinel-2 Land Cover Classifier

## Problem Statement

I have Sentinel-2 L2A scenes over North Africa and the Middle East, delivered as single multi-band GeoTIFFs (B02, B03, B04, B08, SCL at 10 m, uint16, one file per tile). I want to turn any of these images, from any date or season, into a per-pixel map with four classes: **Agricultural**, **Built-up**, **Water** and **Other**.

Existing products (ESA WorldCover, Dynamic World) don't solve this for me. They are fixed-date or annual maps, not a tool I can run on my own images. Dynamic World also requires Google Earth Engine, which I don't have. My constraints are tight:

- **CPU only.** No GPU, local or cloud.
- **No Google Earth Engine account.**
- **About 1 GB of free disk space.** I can't store a training image archive.
- **No SWIR band (B11) in my images.** The classifier has to work from visible bands plus NIR only.
- My images are mostly **arid**, where built-up areas and bare soil or rock look very alike.

## Solution

A Python package with a command-line tool that:

1. **Builds a training dataset without storing imagery.** It streams 256×256 chips of 2021 Sentinel-2 L2A images and matching ESA WorldCover 2021 labels from Microsoft Planetary Computer (no account needed), computes features in memory, and keeps only a compact table of sampled labeled pixels (about 300 MB).
2. **Trains a LightGBM classifier on the CPU** using spectral indices and multi-scale neighborhood and texture features. Those features make up for the missing SWIR band and for the lack of a CNN.
3. **Evaluates honestly.** It splits by geography rather than by pixel, holds out a whole country (Tunisia), scores against ESA's expert-labeled WorldCover validation points, and reports results by class, sub-region and season.
4. **Classifies my own GeoTIFFs** block by block on a CPU. It writes a single-band classified Cloud-Optimized GeoTIFF on exactly the input grid, with cloud, shadow and no-data pixels masked out, plus an optional per-class probability raster.

The same feature-extraction code runs during training and prediction, so there is no train/serve skew.

## User Stories

### Classifying my images

1. As an analyst, I want to run a single command on one of my Sentinel-2 GeoTIFFs and get a land cover map, so that I don't need to write code to classify an image.
2. As an analyst, I want to pass a folder or glob of GeoTIFFs and have each one classified, so that I can process a batch of scenes in one go.
3. As an analyst, I want the output map to have exactly the same CRS, transform, width and height as the input, so that it overlays perfectly in GIS software.
4. As an analyst, I want the output written as a compressed, tiled, Cloud-Optimized GeoTIFF, so that it takes only a few MB of my limited disk.
5. As an analyst, I want the output to carry an embedded color table, so that it displays with meaningful colors in QGIS without manual styling.
6. As an analyst, I want fixed, documented class codes (0 Other, 1 Agricultural, 2 Built-up, 3 Water, 255 no-data/cloud), so that downstream tools can rely on them.
7. As an analyst, I want pixels flagged by SCL as cloud, cloud shadow, cirrus, saturated/defective or no-data to be written as 255, so that the model never guesses under clouds.
8. As an analyst, I want pixels where all bands are 0 (outside the satellite's imaging swath) to be written as 255, so that empty edges of partial tiles aren't misclassified.
9. As an analyst, I want an optional flag that also writes a per-class probability raster (4 bands, 0–100), so that I can see where the model is uncertain and set my own thresholds.
10. As an analyst, I want prediction on a full 10980×10980 tile to run on a regular laptop CPU without running out of memory, so that I don't need special hardware.
11. As an analyst, I want prediction to process the image in overlapping blocks, so that neighborhood features near block edges match what they would be on the full image and no seams appear in the output.
12. As an analyst, I want a progress indicator during prediction, so that I know how long a tile will take.
13. As an analyst, I want prediction to write no temporary imagery to disk beyond the final output, so that it works within my disk budget.
14. As an analyst, I want to choose the output file path explicitly, and for batches an output folder, so that I control where results go.
15. As an analyst, I want prediction to refuse to overwrite an existing output unless I explicitly ask it to, so that I don't lose earlier results by accident.

### Input validation and normalization

16. As an analyst, I want the tool to check that my input has the expected band count, data type and band order, using band descriptions where present, so that a mismatched file fails loudly instead of silently producing garbage.
17. As an analyst, I want the band layout of my files (B02, B03, B04, B08, SCL) defined in one configuration, so that if my export format changes I change one place.
18. As an analyst, I want the tool to read the processing baseline from the Sentinel-2 product name in the filename (e.g. N0512) and remove the +1000 reflectance offset for baselines ≥ 04.00, so that post-2022 images are on the same scale as the training data.
19. As an analyst, I want to override the offset handling explicitly (force on or off) when the filename doesn't follow the standard naming convention, so that renamed files can still be classified correctly.
20. As an analyst, I want a warning when reflectance values after correction fall outside a plausible range, so that I notice wrongly scaled or corrupted inputs.
21. As an analyst, I want the tool to treat 0 as no-data even when the file doesn't declare a no-data value, so that my files work as they are.
22. As an analyst, I want a clear error message when a file has no usable (cloud-free, valid) pixels, so that I'm not left with an all-255 map and no explanation.

### Building the training dataset

23. As a model developer, I want a command that builds the training dataset by streaming from Microsoft Planetary Computer without any account, so that I don't need Google Earth Engine.
24. As a model developer, I want only windowed reads of the Cloud-Optimized GeoTIFFs (no full-tile downloads), so that network usage and memory stay small.
25. As a model developer, I want no chip imagery written to disk, only the sampled pixel feature table, so that the whole dataset fits in about 300 MB.
26. As a model developer, I want chip locations sampled within the MENA extent (about 12–42°N, 18°W–63°E, land only, including Turkey and Iran), so that the model learns the landscapes I'll actually classify.
27. As a model developer, I want chips stratified by sub-region (Maghreb, Nile valley/delta, Levant, Arabian Peninsula, Mesopotamia, Iranian plateau, Turkey, Sahel buffer), so that every part of the region is represented.
28. As a model developer, I want chip selection to oversample places that are mostly urban, cropland or water and undersample pure desert, so that rare classes get enough training examples.
29. As a model developer, I want 2–3 acquisition dates per chip spread across 2021 seasons, so that the model learns how crops look green, bare and in between.
30. As a model developer, I want scenes filtered to low cloud cover over the chip itself (not just tile-level cloud cover), so that the training pixels are mostly clear.
31. As a model developer, I want the same baseline-offset correction applied to Planetary Computer scenes, based on their metadata, so that training and inference inputs are on the same scale.
32. As a model developer, I want WorldCover 2021 classes mapped to my four classes (cropland → Agricultural; built-up → Built-up; permanent water → Water; everything else → Other), so that the labels match my class definitions.
33. As a model developer, I want the WorldCover labels reprojected onto each chip's exact Sentinel-2 grid using nearest-neighbor resampling, so that labels and pixels line up.
34. As a model developer, I want pixels masked by SCL (cloud, shadow, cirrus, saturated, no-data) excluded from sampling, so that the model isn't trained on clouds labeled as land.
35. As a model developer, I want pixel sampling capped per class per chip and overall, so that the final table is roughly class-balanced without huge files.
36. As a model developer, I want each sampled row to record chip ID, scene ID, acquisition date, lon/lat, sub-region, country and geographic split block, so that I can split, analyze and debug by any of these.
37. As a model developer, I want the dataset build to be resumable after an interruption or network failure, so that a crash after hours of streaming doesn't lose everything.
38. As a model developer, I want transient network errors retried with backoff and chips that keep failing logged and skipped, so that one bad scene doesn't stop the build.
39. As a model developer, I want the chip sampling to be reproducible from a random seed, so that I can rebuild the same dataset later.
40. As a model developer, I want a summary at the end of the build (chips processed, skipped, pixels per class, per sub-region, per season), so that I can check the dataset is balanced before training.
41. As a model developer, I want a configurable number of chips and pixels per chip, so that I can do a quick small run before the full build.

### Features

42. As a model developer, I want one feature-extraction module used by both the dataset builder and the predictor, so that train/serve skew is impossible by construction.
43. As a model developer, I want features computed only from B02, B03, B04 and B08 (SCL used only for masking), so that the model works on my 4-band images.
44. As a model developer, I want spectral features such as NDVI, NDWI (green/NIR), brightness and visible-band ratios, so that vegetation and water are separated well.
45. As a model developer, I want multi-scale neighborhood statistics (mean, standard deviation, range) at 3, 7, 15 and 31-pixel windows, so that the model gets spatial context a per-pixel model would otherwise lack.
46. As a model developer, I want texture and edge-density features, so that built-up areas can be told apart from spectrally similar bare soil and rock without SWIR.
47. As a model developer, I want features stored compactly (float16) with a versioned feature list, so that the table stays small and a model can't be used with incompatible features.
48. As a model developer, I want masked or no-data neighbors handled consistently in neighborhood statistics, so that features near clouds and swath edges don't become extreme outliers.

### Training

49. As a model developer, I want a command that trains LightGBM on the pixel table using only the CPU, so that I can train on my laptop in minutes.
50. As a model developer, I want the train/validation/test split made by 2° geographic blocks (70/15/15), with all dates of a chip in the same split, so that spatially correlated pixels don't inflate the scores.
51. As a model developer, I want Tunisia excluded completely from training and validation, so that I can measure how the model does on a truly unseen country.
52. As a model developer, I want early stopping on the validation set, so that the model doesn't overfit.
53. As a model developer, I want class weights or balanced sampling configurable, so that I can trade off precision and recall for rare classes.
54. As a model developer, I want the trained model saved together with its feature version, class mapping, band config and training metadata, so that prediction can check it's compatible.
55. As a model developer, I want training to be reproducible from a seed, so that results can be compared across runs.
56. As a model developer, I want the saved model to be a few MB, so that it fits my disk budget and is easy to share.

### Evaluation

57. As a model developer, I want per-class precision, recall, F1 and IoU, plus macro-F1, so that I judge performance on rare classes and not just overall accuracy.
58. As a model developer, I want a confusion matrix, so that I can see the specific confusions (Built-up ↔ bare soil, Agricultural ↔ grassland, Water ↔ shadow).
59. As a model developer, I want metrics broken down by sub-region and by season, so that I can find where the model is weak.
60. As a model developer, I want metrics reported separately for the geographic test blocks and for held-out Tunisia, so that I see both in-region and unseen-country performance.
61. As a model developer, I want the model scored against the ESA WorldCover expert-labeled validation points within MENA, so that I have an independent measure that isn't just "how well do I copy WorldCover".
62. As a model developer, I want the evaluation report checked against the agreed targets (macro-F1 ≥ 0.75, Built-up F1 ≥ 0.50, Water F1 ≥ 0.90, Agricultural F1 ≥ 0.70, Other F1 ≥ 0.80), so that I know whether v1 is done.
63. As a model developer, I want feature importances in the report, so that I can see which features drive decisions and prune useless ones.
64. As a model developer, I want the evaluation report written as a readable file (metrics tables plus confusion matrices), so that I can compare runs over time.
65. As an analyst, I want to classify my own sample tiles (T36RXV, T36SYB) as part of acceptance, so that I can check visually that the model works on my real data, not just on the benchmark.

### Developer experience

66. As a developer, I want the package installable with a standard Python tool and dependencies pinned, so that the environment is reproducible on Windows.
67. As a developer, I want automated tests for the feature extraction, offset correction, class mapping, masking and blocked prediction, so that refactors don't silently change outputs.
68. As a developer, I want a test proving that blocked prediction with overlap gives the same result as processing the whole image at once, so that I know there are no seams.
69. As a developer, I want a test proving the predictor rejects a model whose feature version doesn't match, so that train/serve skew is caught.
70. As a developer, I want configuration (region extent, sub-regions, chip counts, class caps, windows, held-out country) in one config file, so that experiments don't require code changes.

## Implementation Decisions

### Scope and classes
- **Target region:** MENA, bounding box about 12–42°N and 18°W–63°E, clipped to land, including Turkey and Iran, with a Sahel buffer to about 12°N.
- **Output classes:** 0 = Other, 1 = Agricultural, 2 = Built-up, 3 = Water, 255 = no-data/cloud.
- **Class semantics:**
  - Agricultural means *cropland as land use*: a bare fallow field is still Agricultural. Pasture, orchards and plantations count as Other.
  - "Buildings" was renamed **Built-up** and includes roads and paved surfaces, matching WorldCover class 50.
  - Water means WorldCover permanent water (80). Wetlands and mangroves count as Other.
- **Input:** a single-date Sentinel-2 L2A image. No time series.

### Inputs
- The user's GeoTIFFs: 5 bands, uint16, 10 m, UTM, tiled with deflate compression, band order B02, B03, B04, B08, SCL. SCL is already at 10 m. No no-data value is declared; 0 means no-data.
- **The model uses only B02, B03, B04 and B08.** SCL is used only for masking. The user chose not to add B11 (SWIR) to their exports, and the system accepts that trade-off.
- **Reflectance normalization:** convert to float reflectance (DN/10000) after subtracting 1000 when the processing baseline is ≥ 04.00. For user files the baseline comes from the `N0xxx` part of the product name in the filename, with a manual override. For Planetary Computer scenes it comes from the item metadata.
- **SCL values masked to 255:** 0 (no-data), 1 (saturated/defective), 3 (cloud shadow), 8 and 9 (cloud medium/high probability), 10 (thin cirrus). Snow (11) is not masked and is classified, ending up as Other.

### Modules
- **Configuration:** region extent, sub-region polygons/boxes, held-out country, chip size, chip counts per stratum, dates per chip, cloud thresholds, pixel caps per class, neighborhood windows, the band layout of user files, and random seeds.
- **Image I/O and normalization:** reads a window or block from the user's GeoTIFF or a Planetary Computer COG into a standard in-memory form (4 reflectance bands as float32 plus a validity mask). It handles band layout, baseline offset, no-data and SCL masking. It is the only place that knows about file formats.
- **Feature extraction (shared):** a pure function from that standard in-memory form to a per-pixel feature array with a fixed, versioned feature list. It is used unchanged by both the dataset builder and the predictor.
  - Features: NDVI, NDWI (green/NIR), brightness, visible-band ratios, and neighborhood mean, standard deviation and range at 3/7/15/31-pixel windows over selected bands and indices, plus texture and edge-density measures.
  - Neighborhood statistics are computed with the mask taken into account, so invalid pixels don't contaminate them.
  - It declares the halo size it needs (the largest window radius) so callers can add the right overlap.
- **Label source:** fetches ESA WorldCover 2021 for a chip's footprint from Planetary Computer, reprojects it onto the Sentinel-2 chip grid with nearest-neighbor resampling, and maps it to the 4 classes.
- **Chip sampler:** generates chip locations across MENA, stratified by sub-region and biased toward urban, cropland and water using WorldCover class fractions. It downweights pure desert, assigns each chip to a 2° block and a split, and marks Tunisia as held out. The result is a reproducible chip plan from a seed.
- **Scene finder:** for each chip, queries the Planetary Computer STAC API for 2021 Sentinel-2 L2A scenes and picks 2–3 dates in different seasons whose cloud cover over the chip itself is low.
- **Dataset builder:** for each (chip, date), streams the window, normalizes it, computes features, aligns labels, drops masked pixels, applies per-class caps, and appends rows plus metadata to a Parquet table. A record of finished chips makes it resumable. Network errors are retried with backoff; persistent failures are logged and skipped.
- **Trainer:** loads the Parquet table, trains on the train split and early-stops on the validation split. Class weighting is configurable. It saves a model bundle: the LightGBM model, feature version and list, class mapping, band config, normalization rules, and training metadata.
- **Evaluator:** scores the test blocks, held-out Tunisia, and the WorldCover expert validation points inside MENA (fetched once and cached as a small file). It reports per-class P/R/F1/IoU, macro-F1, confusion matrices, breakdowns by sub-region and season, feature importances, and pass/fail against targets.
- **Predictor:** opens the user's GeoTIFF and validates it. For each 1024×1024 block plus a halo it reads, normalizes, computes features, predicts, and crops the halo away. It writes the class COG with a color table, and optionally the probability COG. It checks the model bundle's feature version against the feature module.
- **CLI:** three commands: `build-dataset`, `train` and `predict` (with an optional `evaluate`).

### Data and storage contracts
- **Pixel table:** one row per sampled pixel. Columns: features (float16), label (uint8), chip ID, scene ID, acquisition date, season, lon/lat, sub-region, country, block ID, split. Target size is about 2–4M rows and roughly 300 MB.
- **Model bundle:** a single file or small folder of a few MB, self-describing, so prediction needs nothing else.
- **Prediction output:** uint8 class COG on the input grid with an embedded color table and nodata = 255. The optional probability COG is uint8, 4 bands, 0–100.
- **Disk budget:** about 1 GB in total. No chip imagery is ever persisted.

### Training and evaluation protocol
- Splits use 2° geographic blocks in a 70/15/15 ratio; all dates of a chip stay in the same split. Tunisia is held out entirely.
- **Acceptance targets (v1):** macro-F1 ≥ 0.75; F1 ≥ 0.90 for Water, ≥ 0.70 for Agricultural, ≥ 0.50 for Built-up and ≥ 0.80 for Other. The Built-up target was lowered because there is no SWIR.
- **Acceptance also requires a visual check** of predictions on the user's sample tiles T36RXV and T36SYB.

### Stack
Python 3.11, rasterio, numpy, scipy (ndimage), lightgbm, pystac-client, planetary-computer, pyarrow, and a CLI framework (typer). pytest for tests, uv for environment management. Runs on Windows with CPU only.

## Out of Scope

- GPU training, deep learning or segmentation models (U-Net, foundation models such as Prithvi). These are a possible later upgrade.
- Google Earth Engine and Dynamic World.
- SWIR bands (B11, B12) and the red-edge bands. The v1 model is strictly 4-band.
- Classifying areas outside MENA, and any promise about accuracy there.
- Multi-date or time-series classification, and change detection.
- Finer classes: separating buildings from roads, pasture or orchards as Agricultural, or crop types.
- Sentinel-2 L1C input, or input layouts other than the configured band layout.
- Downloading or preparing the user's own inference imagery; the tool takes the existing TIFFs as given.
- Hand-labeling tools or label-cleaning workflows.
- A web UI, API service or map viewer; the output is GeoTIFFs for use in QGIS and similar tools.
- Post-processing such as majority filtering, vectorization or area statistics.

## Further Notes

- **Biggest risk:** Built-up versus bare desert soil and rock without SWIR, which is exactly the user's main setting (arid Levant). If the visual check on T36RXV is poor, the first fix is adding B11 to the user's exports. The design keeps the band layout configurable so a SWIR-enabled model can be added later.
- **Label noise ceiling:** WorldCover 2021 is about 77% accurate globally, and its cropland is especially noisy in MENA, where sparse rain-fed fields are often mapped as grassland or bare land. Scores against WorldCover itself overstate quality; the expert validation points are the honest measure.
- **Year mismatch:** training uses 2021 imagery while the user's images are from 2026. Real land cover change since 2021 (new urban areas, new center-pivot fields) adds some label noise during training but doesn't affect inference.
- **Streaming time:** building the dataset depends on Planetary Computer throughput and may take several hours. It must be resumable, and a small "smoke" configuration (e.g. 50 chips) should exist for quick end-to-end checks.
- **Processing-baseline handling** is a known silent-failure risk. It must be covered by tests, and a predicted map with suspicious class shares should prompt checking the offset first.
- **Inspected sample inputs:** T36RXV (full tile, mostly bare soil per SCL) and T36SYB (about 93% no-data at the swath edge). Both are baseline N0512, so the offset applies.
