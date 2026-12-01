# v2: single-image classifier

One monthly composite (`data/composites/<tile>/<tile>_YYYYMM.tif`) in, one class map out. Separate from v1:
it imports the `landcover` package but changes nothing in it, and writes samples to the `v2_samples` kind and runs `v2_*` to the `runs` kind.
The model sees the image's bands/indices, neighbourhood texture (5/11/31 px) and the calendar month.
Accuracy is lower than the annual v1 model (no seasonal signal) -- check `cv_metrics.json`.

All commands from the project root (`v2/run.sh` sets `PYTHONPATH=v2/src`):

```bash
C=v2/configs/single.yaml
v2/run.sh sample  -c $C -v                       # all 12 months of the 13 training tiles (needs v1 `labels`)
v2/run.sh train   -c $C -v [--baseline <v2 run id>]
v2/run.sh predict -c $C --run v2_<...> -i data/composites/36RXV/36RXV_2020*.tif --confidence margin   # one or several images
v2/run.sh predict ... --window 4000 4000 1024 1024   # only a pixel window (col row width height)
PYTHONPATH=v2/src uv run pytest v2/tests -q          # tests
```

`-m/--month` is read from a `..._YYYYMM.tif` file name; pass it for other names.
Output: `predictions/<run_id>/single/<image>_class.tif` (0 water, 1 agricultural, 2 human-made, 3 other, 255 nodata),
`_proba.tif`, optional `_confidence.tif`.

## Seasonal stage 1 (anchor + 3 lags)

`v2/configs/seasonal.yaml` adds a `seasonal` section (`lag_offsets` 3/6/9, `phase_seed`) and the feature groups
`seasonal_lags` (9 point features per lag) and `seasonal_temporal` (stats over the 4 images + 2 NDVI deltas); ~78 features.
Both settings are part of the sample fingerprint, so seasonal and single-image samples never mix. Runs get `kind: seasonal`.
Each training tile gets one month set ({1,4,7,10}, {2,5,8,11}, {3,6,9,12}; seeded, 5/4/4) and only needs those 4 composites;
each is an anchor in turn, lags wrap within the year, and the per-class quota is split over the 4 anchors.

```bash
S=v2/configs/seasonal.yaml
v2/run.sh sample -c $S --storage configs/storage.seasonal-training.yaml -v
v2/run.sh train  -c $S --storage configs/storage.seasonal-training.yaml -v --baseline <v2 run id>
v2/run.sh predict -c $S --run <seasonal run> -i T_202201.tif --lags T_202110.tif T_202107.tif T_202104.tif
```

`--lags` lists the lag composites in the run's offset order (M-3, M-6, M-9; a month earlier or later is accepted). Pixels invalid
in the anchor are 255; invalid lag pixels are predicted with missing lag features. Output goes to `predictions/<run>/seasonal/`
with a `<anchor>.json` recording the model kind and lag months. A seasonal run refuses to predict without lags, a single-image run with them.

### Evaluating a seasonal run

- `cv_metrics.json` has a `by_month` section: out-of-fold metrics per anchor calendar month.
- `train --baseline <run>` writes `comparison.json` with an `acceptance` block: the change in mean agricultural precision
  (needs >= +0.05), agricultural recall (>= -0.02) and macro-F1 (>= 0), each with pass/fail.
- `v2/run.sh holdout -c $S --run <seasonal run>` predicts each holdout tile (never trained on) with all 12 months of the year
  as anchors (lags wrap within the year) and scores them against the tile labels. Writes `evaluation/holdout_seasonal.{json,md}`
  in the run, per tile and per month. Training keeps the 4-image scheme.

## Stage 2: building vs. other human-made

Overview of the hierarchy and its limits: [`docs/classes-and-v2.md`](../docs/classes-and-v2.md).
**CV numbers below are optimistic**: they score only clean pixels (mixed 10-50% building pixels are excluded), and
stage 2 inherits stage 1's errors. Built-up in a refined map = codes 2, 4 and 5 together.
Order: `builtup-labels` -> `builtup-sample` -> `builtup-train` -> `predict --refine-run`.

Settings live in `v2/configs/builtup.yaml` (separate from `single.yaml`). Phase 1, labels from one pinned Overture release
(buildings, road/rail segments, land use; DuckDB over public S3, no credentials, cached in `data/overture/<release>/<tile>/`):

```bash
v2/run.sh builtup-labels -c v2/configs/single.yaml -t 36RUV -v [--preview out.png --window COL ROW W H]
```

Writes `data/labels/<tile>/<tile>_YYYY_builtup_fraction.tif` (footprint fraction) and `..._builtup_label.tif`
(band 1: 1 building, 0 other human-made, 255 unlabelled; band 2: infrastructure mask). Idempotent; rebuilt when the
Overture release, buffers, land-use classes or thresholds change.
Land-use spot check (36RUV, release 2026-10-21.0): there are no `parking`/`railway`/`aeroway` classes; industrial is
`developed/industrial`, quarry is `resource_extraction/quarry`; rail comes from transportation segments.

### Phase 3: train the stage-2 model

```bash
v2/run.sh builtup-train -c v2/configs/single.yaml --parent-run <stage-1 run id> [--baseline <earlier v2b_ run id>]
```

Binary building (1) vs. other human-made (0), same gradient-boosting backend and leave-one-tile-out CV as stage 1,
written to `runs/v2b_<time>_<key>/` with manifest `kind: builtup_stage2` (parent stage-1 run, Overture release, label and
bare-soil thresholds, features). `cv_metrics.json` has per-tile macro-F1 / precision / recall for both classes plus
`per_class_mean`; tiles in `tiles.holdout` that are present in the sample table (`builtup-sample -t <holdout tiles>`)
are excluded from training and CV and scored separately under `holdout`. `evaluation.test_set` in `builtup.yaml` is the
(optional) independent-test hook: it is validated and recorded, but no evaluation command uses it yet.

### Phase 4: fine-scale features and the go/no-go gate

`single_fine` (11 features: 3x3 mean/std of B08, B04, NDBI; B08 gradient magnitude averaged at 3x3 and 5x5; shadow
fraction at 5x5; B08/B04 range at 3x3) needs a 3 px halo, so it fits in the existing 15 px one. Window and patch
implementations are checked for identical output in `v2/tests/test_v2.py`. `v2/configs/builtup_fine.yaml` is
`builtup.yaml` plus this group; the group list is part of the sample fingerprint, so each config gets its own table.

```bash
v2/run.sh builtup-train -c v2/configs/single.yaml -b v2/configs/builtup.yaml      --parent-run <stage-1 run>
v2/run.sh builtup-train -c v2/configs/single.yaml -b v2/configs/builtup_fine.yaml --parent-run <stage-1 run> --baseline <control run>
```

**Gate result (2026-11-10, 13 training tiles, parent `v2_20261110T071335_14aeb84c`, Overture 2026-10-21.0):**

| run | features | CV mean macro-F1 |
|---|---|---|
| `v2b_20261110T135119_2c1d425c` | existing groups (control) | 0.726 |
| `v2b_20261110T135857_3758133d` | + `single_fine` | 0.736 |

The fine-scale group helps on every tile (+0.003 to +0.020; see that run's `comparison.json`) but the mean is below
the ~0.75 gate, so **the baseline is not accepted**. Next step per the plan: more texture features, then a CNN
(separate decision). Caveats: CV scores only clean pixels (optimistic); the hold-out tiles were not sampled, so there
is no `holdout` score yet; the shadow threshold (`SHADOW_B08_MAX`) and bare-soil thresholds are uncalibrated.

### Phase 5: refined prediction

```bash
v2/run.sh predict -c v2/configs/single.yaml --run <stage-1 run id> -i <composite.tif> \
    --refine-run v2b_<stage-2 run id> [-b v2/configs/builtup.yaml] [--window COL ROW W H]
```

Without `--refine-run` the command is unchanged. With it, stage 1 runs as usual, then stage 2 runs only on pixels
stage 1 calls `human_made`. The stage-2 run must have been trained for this stage-1 run (parent run id and config
hash are checked before any prediction; a mismatch is refused). Written to `predictions/<stage-2 run id>/refined/`
(or `--out-dir`):

- `..._refined_class.tif`: 0-3 as in stage 1, plus **4 building** (P >= `prediction.building_min`, default 0.6),
  **5 other_human_made** (P <= `prediction.other_max`, default 0.4) and **2 human_made = built-up, kind undetermined**
  between the two. The colour map is the stage-1 one plus colours for 4 and 5.
- `..._building_proba.tif`: P(building) in whole percent, 255 where stage 2 did not run. Retune the thresholds from it.
- `....json`: class names, the codes (read these instead of hardcoding), thresholds, parent runs, Overture release.

**Built-up in the refined map means codes 2, 4 and 5 together.** The `prediction` thresholds live in
`builtup.yaml` and never change label or sample fingerprints.

### Stage 2 on a seasonal parent

Stage 2 (`builtup-train`) accepts a seasonal stage-1 run as `--parent-run`; the manifest records `parent_kind`.
Stage 2 only ever sees the anchor composite (single-image features), so its sample table is reused as is.
The strict parent-run and config-hash check is unchanged: a stage-2 run trained on a different parent is refused.

```bash
S=v2/configs/seasonal.yaml
v2/run.sh builtup-train -c $S --parent-run <seasonal run> --baseline <existing stage-2 run>   # comparison.json = CV next to the old run
v2/run.sh predict -c $S --run <seasonal run> -i T_202201.tif --lags T_202110.tif T_202107.tif T_202104.tif \
    --refine-run v2b_<stage-2 run>
```

The refined `....json` then also carries `model_kind: seasonal`, `lag_offsets`, `lag_images` and `lag_months`.
A seasonal run without `--lags` (or a single-image run with them) is refused with `--refine-run` too.
