# Plan: LandCoverNet → 50m → XGBoost Land Cover Classifier

> Source PRD: `prd/landcovernet-50m-xgboost.md`

## Architectural decisions

Durable decisions that apply across all phases:

- **Three runnable stages** (US 35): `download`, `training-data build`, `train/infer`. Each stage runs and is debugged independently.
- **Data scope**: `landcovernet_af_v1` only (Africa, ~1,980 chips / ~66 MGRS tiles). Other continents deferred.
- **Bands downloaded**: `B02, B03, B04, B08, B11, SCL` + the label raster per chip. No Sentinel-1 / Landsat-8 / other bands.
- **Feature contract (shared, byte-for-byte between train and inference)**: fixed 8-column vector in fixed order
  `[B02, B03, B04, B08, B11, NDVI, NDWI, NDBI]`.
  - Reflectance harmonized to float: `DN/10000`, with `−1000` BOA offset applied to post-baseline-04.00 (post-Jan-2022) scenes only.
  - `NDVI = (B08−B04)/(B08+B04)`, `NDWI = (B03−B08)/(B03+B08)`, `NDBI = (B11−B08)/(B11+B08)`.
  - SCL used **only** to mask clouds (keep 4/5/6/7/11; drop 3/8/9/10), then discarded — never a model feature.
  - Temporal reduction: per-pixel **median** over clear dates (annual for training; chosen window for inference), built by shared code.
  - All features on the 50m target grid.
- **Label contract**: 7→4 explicit lookup — Water→Water; Artificial Bare Ground→Human Made; Cultivated Vegetation→Agricultural; Natural Bare Ground / Woody Vegetation / (Semi)Natural Vegetation / Permanent Snow-Ice → Other. Buildings intentionally excluded. Remap applied **before** coarsening; coarsening is **majority vote (mode)** over 5×5 blocks of 10m pixels to 50m; per-cell purity retained. Categorical and continuous resampling stay on **separate code paths**.
- **Validity contract**: a valid pixel requires label purity ≥ threshold (default ~60%) **AND** ≥1 clear observation in the composite. Training drops invalid pixels; inference writes NoData `255`.
- **Model**: XGBoost `multi:softprob`, `num_class=4`. Split by MGRS tile group (GroupKFold / GroupShuffleSplit keyed on tile ID) — never random pixel/chip splits. Inverse-frequency `sample_weight`. Report macro-F1, per-class precision/recall, confusion matrix.
- **Inference output**: georeferenced single-band 50m GeoTIFF carrying the composite's CRS/transform, NoData `255`, processed in rasterio block windows from day one.
- **Reused engine**: `stack_tile_bands.py` is the shared resample-and-stack component (mixed native resolutions, categorical vs continuous methods, configurable target resolution defaulting to 50m). Note: it currently matches only `*.jp2` Copernicus-named files; a small filename/format adaptation is needed so it also serves LandCoverNet GeoTIFF chips.
- **Runtime**: install `boto3`, `xgboost`, `scikit-learn`, and a STAC client (e.g. `pystac-client`) into `.venv`. `numpy` and `rasterio` are already present.

---

## Phase 1: Bootstrap & source verification

**User stories**: 2, 36 (foundation for 1)

### What to build

Verify the ground truth of the data source before any bulk work, and make the environment reproducible. Install `boto3`, `xgboost`, `scikit-learn`, and a STAC client into `.venv`. Then probe the real source.coop S3 endpoint and bucket path for `landcovernet_af_v1` using unsigned/public access, determine whether a STAC catalog exists, and (preferring the STAC catalog if present) enumerate chips, dates, and per-date band assets so later steps traverse real paths instead of guessing.

### Acceptance criteria

- [ ] `boto3`, `xgboost`, `scikit-learn`, and a STAC client are installed in `.venv` and importable.
- [ ] The exact S3 endpoint + bucket path for `landcovernet_af_v1` is confirmed and recorded.
- [ ] Whether a STAC catalog exists is determined; if present, it is the enumeration source.
- [ ] A verification script lists real chip IDs, their per-date `source` folders, and available band asset keys for at least one chip.

---

## Phase 2: Scoped, resumable download

**User stories**: 1, 3, 4, 5, 6

### What to build

A `download` stage that pulls, over unsigned/public S3, only the needed assets — `B02, B03, B04, B08, B11, SCL` plus the label raster — for chips in `landcovernet_af_v1`. Iterating each chip's per-date `source` folders builds an annual time series. Downloads are resumable: already-present, complete files are skipped so an interrupted run continues instead of restarting.

### Acceptance criteria

- [ ] Only the 6 bands + label raster are downloaded; Sentinel-1/Landsat-8 and unused bands are never fetched.
- [ ] Download is scoped to `landcovernet_af_v1` only.
- [ ] Re-running skips already-downloaded files (verifiable by a no-op second run).
- [ ] At least one chip is fully on disk with all its per-date `source` folders and its label raster.

---

## Phase 3: Shared feature-composite core (the parity contract)

**User stories**: 7, 8, 9, 10, 11, 12, 13 (shared engine backing 29, 30)

### What to build

The single shared module that both training and inference call, turning a chip's (or tile's) per-date bands + SCL into a 50m 8-band feature stack. Per date: mask pixels with SCL (keep 4/5/6/7/11, drop 3/8/9/10). Compute the per-pixel **median** of `B02/B03/B04/B08/B11` over clear dates only. Harmonize reflectance to float (`DN/10000`, `−1000` offset for post-baseline scenes). Derive NDVI, NDWI, NDBI. Resample to 50m via `stack_tile_bands.py` (adapting it to read LandCoverNet GeoTIFFs). SCL is discarded after masking. Output the fixed 8-band stack in order `[B02, B03, B04, B08, B11, NDVI, NDWI, NDBI]`. This module is the train/inference parity guarantee — it must be the only place the 8-feature vector is constructed.

### Acceptance criteria

- [ ] Running the module on one chip produces an 8-band 50m GeoTIFF with bands in exact contract order and correct band descriptions.
- [ ] SCL cloud codes 3/8/9/10 are excluded from the composite; 4/5/6/7/11 are kept; SCL is not present as an output band.
- [ ] Reflectance is float-harmonized with the `−1000` offset applied only to post-baseline-04.00 scenes.
- [ ] Indices match the contract formulas; a pixel with no clear dates yields an empty/undefined composite value (flagged, not faked).

---

## Phase 4: Label pipeline & training-matrix assembly

**User stories**: 14, 15, 16, 17, 18, 19, 20, 21, 22

### What to build

The rest of the `training-data build` stage. Remap the 7-class label raster to the 4 target classes via the explicit lookup **before** coarsening (Buildings excluded). Coarsen labels from 10m to 50m by **majority vote (mode)** over each 5×5 block — never averaging — on a code path separate from the continuous band resampling, and retain per-50m-cell **purity** (fraction of the 25 children agreeing). Build a per-pixel valid mask requiring purity ≥ threshold (default ~60%) AND ≥1 clear composite observation; drop empty-composite pixels. Assemble the training matrix as one row per valid 50m pixel: 8 features + 1 label.

### Acceptance criteria

- [ ] 7→4 remap matches the label contract exactly; Buildings never appears as a class.
- [ ] Label coarsening is mode over 5×5 blocks (no averaged/intermediate class IDs); categorical and continuous resampling use separate code paths.
- [ ] Per-cell purity is computed and retained; pixels below the purity threshold or without a clear observation are excluded.
- [ ] Output is a matrix of `[8 features + label]` rows with reported per-class row counts; empty-composite pixels are absent.

---

## Phase 5: Train, evaluate, persist

**User stories**: 23, 24, 25, 26, 27

### What to build

The training half of the `train/infer` stage. Train an XGBoost classifier with `multi:softprob` and `num_class=4`. Split by **MGRS tile group** (GroupKFold / GroupShuffleSplit keyed on tile ID) so same-tile chips never straddle train/test. Apply inverse-frequency class weighting via `sample_weight`. Report macro-F1, per-class precision/recall, and a confusion matrix (not plain accuracy). Persist the trained model together with the exact feature ordering and any preprocessing constants so inference reproduces training precisely.

### Acceptance criteria

- [ ] Model trains with `multi:softprob`, `num_class=4`, and inverse-frequency `sample_weight`.
- [ ] Train/test split is by MGRS tile ID group; no tile appears in both train and test.
- [ ] Evaluation prints macro-F1, per-class precision/recall, and a confusion matrix.
- [ ] A persisted model artifact plus feature ordering + preprocessing constants are written and can be reloaded.

---

## Phase 6: Full-tile windowed inference

**User stories**: 28, 29, 30, 31, 32, 33, 34

### What to build

The inference half of the `train/infer` stage. Download fresh Sentinel-2 scenes for a chosen tile and time window from the Copernicus STAC API. Build the imagery into the **same** window-median composite as training by reusing the Phase 3 shared core (SCL-masked, 5 bands, harmonized reflectance, 50m, +3 indices) and `stack_tile_bands.py` for the multiband stack. Run inference over an **entire tile** in rasterio block windows, flattening each `(8,H,W)` block to `(H·W,8)`, predicting, and reshaping to `(H,W)`. Write invalid/empty-composite pixels as NoData `255`. Output a georeferenced single-band 50m GeoTIFF carrying the composite's CRS and transform.

### Acceptance criteria

- [ ] STAC download fetches a chosen tile/window; inference features are built by the identical Phase 3 core code as training.
- [ ] Inference runs windowed/blocked (rasterio block windows), so memory stays bounded regardless of tile/mosaic size.
- [ ] Invalid/empty-composite pixels are written as NoData `255`, not guessed.
- [ ] Output is a single-band 50m GeoTIFF with correct CRS/transform that overlays correctly in GIS.
