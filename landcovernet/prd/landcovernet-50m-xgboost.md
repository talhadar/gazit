# LandCoverNet → 50m → XGBoost Land Cover Classifier

## Problem Statement

I want to build a land cover classifier that predicts four classes I care about — **Water, Human Made, Agricultural, and Other** — from Sentinel-2 imagery, at **50m resolution**, and be able to run it across an **entire Sentinel-2 tile**, not just small chips.

The LandCoverNet dataset gives me human-verified labels plus bundled Sentinel-2 source imagery, but it's at 10m, it's organized as 256×256 chips with a full-year time series per chip, and its label taxonomy (7 classes) doesn't match the 4 classes I actually want. I need a repeatable pipeline that downloads this data, coarsens it to 50m correctly, assembles a training matrix, trains an XGBoost model, and applies that model to fresh, full Sentinel-2 tiles downloaded later from the Copernicus STAC API. I don't want the model to silently produce garbage from resampling mistakes, cloud contamination, taxonomy mismatches, or train/inference feature drift.

## Solution

A three-stage Python pipeline:

1. **Download** the bundled Sentinel-2 imagery and land cover labels for LandCoverNet Africa (v1) from source.coop over S3.
2. **Build training data** by, per chip: masking clouds with SCL, computing an annual **median composite** of five bands, resampling to 50m, deriving spectral indices, remapping the 7-class labels to my 4 classes, and coarsening labels to 50m by majority vote — producing an 8-feature-per-pixel training matrix paired with 50m labels.
3. **Train and infer**: train an XGBoost multiclass model with spatial (tile-grouped) validation and class weighting, then run it on entire fresh Sentinel-2 tiles downloaded from Copernicus STAC, reproducing the *exact same* 8-feature construction so training and inference are consistent.

The existing `stack_tile_bands.py` (mixed-native-resolution resample-and-stack to a common target resolution) is reused as the resampling/stacking engine for both the training composites and the inference tiles.

## User Stories

1. As a developer, I want to download LandCoverNet Africa v1 (labels + bundled Sentinel-2 source imagery) from source.coop over S3 using boto3 with unsigned/public access, so that I don't depend on the deprecated Radiant MLHub API.
2. As a developer, I want the download step to first verify the exact source.coop S3 endpoint/bucket path and whether a STAC catalog exists, so that I enumerate chips, dates, and band assets reliably instead of guessing paths.
3. As a developer, I want downloads to be resumable and skip already-downloaded files, so that interrupted large downloads don't restart from scratch.
4. As a developer, I want to scope the initial download to `landcovernet_af_v1` only, so that I can validate the pipeline before expanding to other continents.
5. As a developer, I want to download only the bands I use (B02, B03, B04, B08, B11, SCL) plus the label raster per chip, so that I don't waste bandwidth and disk on unused bands or Sentinel-1/Landsat-8 assets.
6. As a data engineer, I want to iterate over each chip's per-date `source` folders, so that I can build an annual time series per chip.
7. As a data engineer, I want to mask each date's pixels using SCL (keeping vegetation/bare/water/unclassified/snow, dropping cloud/shadow/cirrus), so that clouds don't contaminate the composite.
8. As a data engineer, I want to compute a per-pixel **median** composite of B02/B03/B04/B08/B11 over only the clear dates in the year, so that I get one robust, seasonally-averaged image per chip.
9. As a data engineer, I want SCL used strictly as a masking layer and then discarded, so that a categorical cloud-code layer never becomes a numeric model feature.
10. As a data engineer, I want to convert all reflectance to float reflectance (DN/10000) and apply the −1000 BOA offset to post-baseline-04.00 (post-Jan-2022) scenes, so that 2018 training imagery and later Copernicus inference imagery share the same physical units.
11. As a data engineer, I want to derive NDVI, NDWI, and NDBI from the composite bands, so that my four target classes are more separable (water via NDWI, agriculture via NDVI, human-made via NDBI).
12. As a data engineer, I want a fixed 8-column feature vector `[B02, B03, B04, B08, B11, NDVI, NDWI, NDBI]` in a fixed order, so that training and inference feature matrices are byte-for-byte compatible.
13. As a data engineer, I want to resample the composite from native 10m/20m to 50m, so that all features live on the target grid.
14. As a data engineer, I want to remap the 7 LandCoverNet classes to my 4 classes via an explicit lookup table (Water→Water, Artificial Bare Ground→Human Made, Cultivated Vegetation→Agricultural, everything else→Other), so that the target taxonomy is exactly what I want.
15. As a data engineer, I want "Buildings" explicitly excluded as its own class because LandCoverNet cannot separate buildings from other artificial surfaces, so that I don't chase an unlearnable target.
16. As a data engineer, I want the label raster remapped to 4 classes *before* coarsening, so that the majority vote is computed in my target taxonomy.
17. As a data engineer, I want the label raster coarsened from 10m to 50m by **majority vote (mode)** over each 5×5 block of 10m pixels, never by averaging, so that categorical class IDs are not corrupted into meaningless intermediate values.
18. As a data engineer, I want to compute and retain the majority-class **purity** (fraction of the 25 child pixels agreeing) per 50m cell, so that I can filter ambiguous mixed pixels.
19. As a data engineer, I want to keep the label and band resampling on **separate code paths**, so that categorical and continuous data are each handled with the correct method.
20. As a data engineer, I want a per-pixel **valid mask** that requires both label purity ≥ a threshold (default ~60%) and at least one clear observation in the composite, so that only trustworthy pixels enter training.
21. As a data engineer, I want empty-composite pixels (no clear dates all year) dropped from training, so that undefined medians never become fake feature values.
22. As a data scientist, I want the training matrix assembled as one row per valid 50m pixel (8 features + 1 label), so that XGBoost trains per-pixel.
23. As a data scientist, I want to train an XGBoost classifier with `multi:softprob` and `num_class=4`, so that I get probabilistic multiclass predictions for my 4 classes.
24. As a data scientist, I want train/test splitting done by **MGRS tile group** (GroupKFold / GroupShuffleSplit keyed on tile ID), so that spatially-correlated chips from the same tile never straddle train and test and inflate my scores.
25. As a data scientist, I want inverse-frequency class weighting applied via sample weights, so that the dominant "Other" class doesn't cause the model to ignore rare Water and Human Made pixels.
26. As a data scientist, I want evaluation reported as macro-F1, per-class precision/recall, and a confusion matrix rather than plain accuracy, so that I see true performance on rare classes.
27. As a data scientist, I want the trained model persisted to disk along with the exact feature ordering and any preprocessing constants, so that inference reproduces training precisely.
28. As an analyst, I want to download fresh Sentinel-2 scenes for a chosen tile and time window from the Copernicus STAC API, so that I can classify current imagery not in LandCoverNet.
29. As an analyst, I want the inference imagery built into the **same annual/window median composite** (SCL-masked, 5 bands, harmonized reflectance, 50m, plus the 3 indices) as training, so that the model sees identically-constructed features.
30. As an analyst, I want to reuse `stack_tile_bands.py` to resample and stack the inference bands to a 50m multiband GeoTIFF, so that the stacking logic is shared between training and inference.
31. As an analyst, I want inference to run on an **entire tile** by flattening the `(8, H, W)` feature stack to `(H·W, 8)`, predicting, and reshaping back to `(H, W)`, so that chip size is irrelevant to the per-pixel model.
32. As an analyst, I want inference processed in **windowed/blocked** fashion (rasterio block windows) from the start, so that memory stays bounded and the same code scales from one tile to a large mosaic.
33. As an analyst, I want invalid/empty-composite pixels written as an explicit NoData value (e.g. 255) in the prediction raster, so that unpredictable pixels are honestly marked rather than guessed.
34. As an analyst, I want the output prediction written as a georeferenced single-band GeoTIFF carrying the composite's CRS and transform, so that results overlay correctly in GIS.
35. As a developer, I want the pipeline organized into distinct download, training-data-build, and train/infer stages, so that each can be run and debugged independently.
36. As a developer, I want boto3 and the geospatial dependencies installed into the project virtual environment, so that the pipeline runs reproducibly.

## Implementation Decisions

**Modules (three stages):**
- A **download** module: S3/boto3 access to source.coop (`landcovernet_af_v1`), unsigned public reads, resumable, filtered to needed bands + labels. First action verifies the real S3 endpoint/bucket path and checks for a STAC catalog (prefer walking the STAC catalog for chip/date/asset enumeration if present).
- A **training-data build** module: per-chip SCL masking, annual median composite of B02/B03/B04/B08/B11, reflectance harmonization, index derivation, 50m resampling, 7→4 label remap, majority-vote label coarsening with purity, valid-pixel masking, and assembly of the per-pixel training matrix.
- A **train/infer** module: XGBoost training with tile-grouped CV and class weights, evaluation reporting, model persistence, and windowed full-tile inference.

**Reused component:**
- `stack_tile_bands.py` is the shared resample-and-stack engine (already handles mixed 10m/20m/60m native resolutions, categorical vs continuous resampling, and a configurable target resolution defaulting to 50m). Used for both training composites and inference tile stacks.

**Feature contract (fixed, shared by training and inference):**
- 8 columns in order: `B02, B03, B04, B08, B11, NDVI, NDWI, NDBI`.
- Reflectance harmonized to float (DN/10000, −1000 offset for post-2022 baseline scenes).
- NDWI = (B03−B08)/(B03+B08); NDVI = (B08−B04)/(B08+B04); NDBI = (B11−B08)/(B11+B08).
- SCL used only to mask clouds (keep classes 4/5/6/7/11; drop 3/8/9/10), then discarded.
- Temporal reduction: per-pixel **median** over clear dates (annual for training; a chosen window for inference), built identically on both sides.

**Label contract:**
- 7→4 lookup table: Water→Water; Artificial Bare Ground→Human Made; Cultivated Vegetation→Agricultural; Natural Bare Ground / Woody Vegetation / (Semi)Natural Vegetation / Permanent Snow-Ice → Other.
- Remap applied before coarsening; coarsening is majority vote (mode) over 5×5 blocks to 50m; per-cell purity retained.
- Buildings intentionally excluded (not separable in LandCoverNet).

**Validity contract:**
- Valid pixel requires label purity ≥ threshold (default ~60%) AND ≥1 clear observation in the composite.
- Training drops invalid pixels; inference writes NoData (255) for them.

**Modeling decisions:**
- XGBoost `multi:softprob`, `num_class=4`.
- Split by MGRS tile ID group (GroupKFold) — no random pixel/chip splits.
- Inverse-frequency `sample_weight` for imbalance.
- Report macro-F1, per-class precision/recall, confusion matrix.

**Inference decisions:**
- Full-tile prediction via reshape sandwich `(8,H,W)→(H·W,8)→predict→(H,W)`.
- Windowed/blocked processing (rasterio block windows) from day one.
- Output = georeferenced single-band 50m GeoTIFF with NoData for invalid pixels.

**Runtime prerequisites:**
- Install boto3 (not currently in `.venv`) plus rasterio/numpy/xgboost/scikit-learn and a STAC client (e.g. pystac-client) for inference downloads.

## Out of Scope

- Detecting/predicting **buildings** as a distinct class (LandCoverNet cannot separate buildings from other artificial surfaces; would require a building-footprint dataset — a separate project).
- Using **Sentinel-1** or **Landsat-8** modalities from LandCoverNet.
- Continents other than **Africa** in the first iteration (Asia/Australia/Europe/North America/South America deferred).
- Using STAC/Copernicus downloads to **gap-fill training** dates — STAC is inference-only.
- Deep-learning / CNN approaches (the per-pixel XGBoost design deliberately has no spatial context; any spatial/texture features are out of scope for v1).
- Multi-temporal (per-season) feature stacks — v1 uses a single annual median composite, not multiple phenological slices.
- Hyperparameter search / model-tuning automation beyond a sensible default XGBoost configuration.
- Serving/API deployment of the model; this is a batch/offline pipeline.

## Further Notes

- The most important cross-cutting invariant is **train/inference feature parity**: the 8-column vector, its order, the SCL masking rule, the reflectance harmonization, the median-composite construction, and the 50m grid must be produced by shared code so the model never sees mismatched inputs.
- The **−1000 BOA reflectance offset** for post-baseline-04.00 Sentinel-2 products is a known silent-failure source: 2018 LandCoverNet imagery predates it, but later Copernicus scenes apply it. The spectral indices are scale/offset-invariant and partially mitigate this, but raw bands are not, so harmonization is required.
- Expect **severe class imbalance** ("Other" dominant; Water and especially Human Made rare); this is why macro-F1 and class weighting are mandatory, not optional.
- Africa v1 is ~1,980 chips across ~66 tiles — a good size to validate the full pipeline before scaling.
- First concrete build tasks: (1) verify the source.coop S3 endpoint/bucket path and STAC catalog existence; (2) install boto3 and geospatial deps into `.venv`.
