# v3: one-stage land-cover model with OpenStreetMap labels

Five classes in one stage: `0 water, 1 agricultural, 2 building, 3 other_human_made, 4 other, 255 nodata`
(renumbered from v2: read codes from the config/manifest, never hardcode v2's). Design: `prds/prd-v3-one-stage.md`.

Self-contained: `v3/src/landcover_v3` may import only shared infrastructure from `landcover` (storage, paths, logging,
compositing, search/fetch, AOI, runs). It must not import `landcover_v2` or v1 model modules (labels, sample, train,
features, predict, evaluate); `v3/tests/test_import_boundary.py` enforces this. v3 files live under the `v3/` prefix
of the `labels` kind (labels, OSM cache), so nothing of v1/v2 is touched.

## Phase 1: water, agricultural, building and other_human_made labels

```bash
v3/run.sh labels -c v3/configs/v3.yaml -t 36RUV -v                       # label raster for a tile
v3/run.sh labels -c v3/configs/v3.yaml -t 36RUV --preview /tmp/p.png --preview-month 6 --window 4000 4000 1024 1024
PYTHONPATH=v3/src uv run pytest v3/tests -q                              # tests
```

- Buildings come from the ohsome API (`osm.api_url`) at `osm.snapshot` (2021-07-01), filter `building=*` minus
  `no/ruins/construction`. The answer is cached per snapshot, tile and tag filter (`labels/v3/osm/...`): a rerun makes no
  API calls. A box that times out or is too dense is quartered (`osm.max_depth`) and stitched by OSM id.
  An unreachable API or a truncated/error answer raises `OsmError`; no cache and no label raster is written.
- `labels/v3/<tile>/<tile>_<year>_building_fraction.tif`: share of each pixel covered by footprints (4x4 sub-pixels).
  Label rasters are **per tile-month** (see Water below).
- The label raster stores the label fingerprint (`inputs_hash` tag): class codes, OSM snapshot and tag filter, thresholds.
  A change rebuilds it; fetch settings (URL, timeouts, splitting) do not.

### other_human_made (code 3)

- Three more ohsome queries per tile, cached like buildings (`labels/v3/osm/<snapshot>/<tile>_<key>/{roads,rail,areas}.json`):
  roads (`highway` classes listed in `osm.other_human_made.road_widths`, lines buffered to that width; path/track/footway
  are not listed so they are ignored), rail (`rail_tags`, buffered by `rail_width`, 6 m) and area polygons (`areas`:
  runway/taxiway/apron, parking, industrial/commercial/retail, construction, quarry, landfill, railway land use, solar,
  power plant/substation, man_made works). `area_exclude` (residential, aerodrome, military, cemetery, pitch) always wins.
- All tag lists, widths and `labels.other_human_made_min_fraction` are part of the label fingerprint.
- `..._other_human_made_fraction.tif`: covered share per pixel. Label raster bands: `label` (training) and `label_score`
  (scoring). Code 3 where the share >= 0.5 and the pixel is not a building (building wins).
- **Mixed pixels** (some building or infrastructure cover, neither qualifying) are `255` in `label` (not trained on). In
  `label_score` they carry the majority of building / other_human_made / uncovered; where uncovered wins they stay `255`
  until the remaining classes exist.
- The preview (`--preview`) shows building in red, other_human_made in blue and both fraction rasters.

### agricultural (code 1)

- One more ohsome query per tile (`.../agricultural.json`): `landuse` polygons with a value in `osm.agricultural.landuse`
  (farmland, orchard, vineyard, greenhouse_horticulture, plant_nursery, allotments). Orchards count as agricultural.
  Meadow, grass and farmyard are not listed, and polygons with other values are dropped even if the answer holds them.
- The tag list and `labels.agricultural_min_fraction` (0.5) are part of the label fingerprint.
- `..._agricultural_fraction.tif`: farmland share per pixel. Agricultural is **last** in the overlap order
  (water, building, other_human_made, agricultural): a pixel is agricultural when the farmland share left after building and
  other_human_made take their part is >= the threshold, so roads, buildings and water inside a field keep their own class.
  A road narrower than half a pixel inside a field leaves the pixel agricultural. Pixels that stay below every threshold but
  hold built cover are mixed (untrained), as before; agricultural joins the majority vote of `label_score`.
- The preview shows agricultural in green and the farmland fraction.

### other (code 4) and the WorldCover / Esri check

- `other` = dry pixel with **no** OSM cover at all (building, infrastructure and farmland share all 0) where neither WorldCover
  2021 nor Esri 2021 says cropland or built-up (`labels.other_check`: WorldCover 40, 50; Esri 5, 7). The two maps **only remove**
  pixels from `other` (they stay `255`, not trained on); they never create or change codes 0-3.
- The maps are read onto the tile grid once per tile (nearest neighbour) and stored as `..._<year>_other_check.tif` (bands
  `worldcover_check`, `esri_check`); the check codes are in the label fingerprint. `LANDCOVER_ESRI_URL` overrides the Esri
  source (template with `{zone_band}`, `{year}`, `{next_year}`).
- Partly covered pixels (some OSM cover, nothing qualifying) are still not trained on, but `label_score` now gives them the
  majority class, which is `other` when the uncovered part holds most of the pixel (unless the check removed it).

## Label coverage report

```bash
v3/run.sh labels -c v3/configs/v3.yaml -v            # all 13 training + 3 holdout tiles, every month (needs the SCL sidecars)
v3/run.sh report -c v3/configs/v3.yaml -v            # labels/v3/report/coverage.{json,md} + previews/*.png
v3/run.sh report -c v3/configs/v3.yaml -t 36RUV --no-previews
```

- Per tile and class: labelled pixels per month (mean over the built months, with min/max), share of the tile, and a
  `skipped` flag when the mean is below `labels.min_class_pixels` (report only, not in the fingerprint).
- Share left out of training, by exclusive reason: `no_valid_scl`, `water_disagreement`, `mixed`, `worldcover_check`,
  `esri_check`, `both_checks`.
- The report records the OSM snapshot, the label fingerprint, thresholds, check codes and the ohsome tag filters.
- Previews: `report.previews_per_tile` windows of `report.preview_size` px per tile, the most class-diverse of
  `report.preview_month` (imagery, labels over imagery, fractions, SCL share and the check panel).

## SCL water share (sidecar rasters)

```bash
v3/run.sh water -c v3/configs/v3.yaml -v                       # backfill: 16 tiles x 12 months of 2021 + the Gaza months and their lags
v3/run.sh water -c v3/configs/v3.yaml -t 36RXV -m 1 7 --force  # restrict / recompute
```

- `composites/<tile>/<tile>_YYYYMM_water_share.tif` (next to the composite, which is unchanged): float32, 10 m, per pixel the
  share of valid observations in the month that SCL classes as water (class 6); NaN where there is no valid observation.
  Computed from the SCL layers alone (no band is downloaded; SCL files are deleted after reading unless `--keep-raw`).
- "Valid" is the compositing definition: not in `compositing.scl_bad` and not within `dilation_px_20m` of a dilated cloud class.
  Keep `compositing:` in `v3.yaml` equal to the config the composites were built with.
- Idempotent: the `inputs_hash` tag covers the invalid-SCL settings, the water class and the month's scene set; a current
  sidecar is skipped, a changed one is recomputed. One failing month does not stop the run; the summary log lists built /
  current / no-scenes / failed tile-months, and a rerun resumes.
- Backfill plan: all months of `year` for train + holdout tiles, plus `water.extra` months (Gaza 36RXV 2022-01, 2022-07) and
  their lag months (`water.lags` 3/6/9 seasonal, 12 yearly).

## Water labels (code 0), per tile-month

```bash
v3/run.sh labels -c v3/configs/v3.yaml -t 36RUV -m 1 7 -v     # needs the month's SCL sidecar (run `water` first)
```

- `labels/v3/<tile>/<tile>_<year><MM>_label.tif` (bands `label`, `label_score`): one per month. The OSM-only fractions
  (`building_fraction`, `other_human_made_fraction`, `osm_water_fraction`) are per tile and computed once.
- OSM water = inland polygons (`osm.water.tags`: `natural=water`, `water=*`, `waterway=riverbank`, `landuse=reservoir|basin`;
  ohsome query cached as `water.json`) **or sea** = the tile minus the land polygons in `land/land.parquet`
  (`scripts/build_land_mask.py`). A tile not inside the mask's coverage fails rather than guessing sea.
- Per month, with `s` = SCL water share of the month's sidecar and `w` = OSM water share of the pixel:
  - water (0): `w >= labels.water_min_fraction` AND `s >= labels.scl_water_min` (0.5)
  - not-water, free to carry building / other_human_made: `w` below that AND `s <= labels.scl_not_water_max` (0.1)
  - everything else (OSM and SCL disagree, `s` between 0.1 and 0.5, or no valid SCL observation) is `255` in both bands.
- Overlap order: water, building, other_human_made, agricultural. Water is a label only: nothing applies it when predicting.
- The thresholds are config values and in the label fingerprint. A month's raster also stores a hash of the static
  fingerprint and that month's sidecar `inputs_hash`, so a changed scene set rebuilds only that month. A month without a
  sidecar is skipped with a warning and the command exits 1.
- `--preview` takes `--preview-month`: cyan = water, plus the SCL share panel. Compare a wet and a dry month of a
  reservoir or wadi to see it leave training.
