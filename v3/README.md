# v3: one-stage land-cover model with OpenStreetMap labels

Five classes in one stage: `0 water, 1 agricultural, 2 building, 3 other_human_made, 4 other, 255 nodata`
(renumbered from v2: read codes from the config/manifest, never hardcode v2's). Design: `prds/prd-v3-one-stage.md`.

Self-contained: `v3/src/landcover_v3` may import only shared infrastructure from `landcover` (storage, paths, logging,
compositing, search/fetch, AOI, runs). It must not import `landcover_v2` or v1 model modules (labels, sample, train,
features, predict, evaluate); `v3/tests/test_import_boundary.py` enforces this. v3 files live under the `v3/` prefix
of the `labels` kind (labels, OSM cache), so nothing of v1/v2 is touched.

## Phase 1: building and other_human_made labels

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
  `..._label.tif`: `2` where fraction >= `labels.building_min_fraction`, else `255` (the other classes come later).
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
