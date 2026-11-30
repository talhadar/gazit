# Class codes and the building / other human-made extension

## Class codes are extensible

v1 and the v2 single-image model (stage 1) output `0 water, 1 agricultural, 2 human_made, 3 other, 255 nodata`.
The authoritative mapping is `classes.names` in the config and `classes` in each run's `manifest.json`
(and in the `.json` next to a refined map). **Do not hardcode "3 = everything else" or the new codes.**
New classes will be added as new codes; "other" shrinks accordingly. Downstream code should read the manifest.

The refined output adds `4 building` and `5 other_human_made`. In a refined map, `2 human_made` means
"built-up, kind undetermined" (stage 2 was not confident either way).

> **Built-up = codes 2, 4 and 5 together.** Counting only code 2 (or only 4) in a refined map silently drops pixels.

## The hierarchy: single-image model, then building vs. other human-made

Two models, chained. Neither replaces the other, and v1 and stage 1 are never modified.

1. **Stage 1** (`v2/configs/single.yaml`): one monthly Sentinel-2 composite -> water / agricultural / human_made / other.
   It decides what is human_made.
2. **Stage 2** (`v2/configs/builtup.yaml`, binary): runs only on pixels stage 1 calls human_made and estimates
   P(building) vs. other human-made surface (roads, industrial, parking, rail, airport, quarry, construction).

How stage 2 is built:

- **Labels**: Overture Maps (buildings, road/rail segments, land use) from one pinned release, cached per tile.
  Building = footprint fraction >= 0.5; other human-made = fraction < 0.1 on mapped infrastructure; everything
  else is unlabelled and not trained on. Only pixels where WorldCover 2021 and Esri 2021 both say built-up are
  eligible, and building labels on bare-soil-like pixels are dropped (Overture is newer than the 2021 imagery).
- **Features**: the single-image groups plus the fine-scale group `single_fine` (3x3 statistics, gradient,
  shadow fraction, local range), registered in `features.py` with a 3 px halo.
- **Inference**: stage 1, then stage 2 on stage-1 human_made pixels. P >= 0.6 -> 4, P <= 0.4 -> 5, otherwise 2.
  A P(building) raster is written so thresholds can be retuned without re-predicting.

Commands for each step (labels, sample, train, predict with `--refine-run`) and the current results are in
[`v2/README.md`](../v2/README.md). The web UI (`v3`) has a *refine run* selector and can display the P(building) layer.

## Limits to keep in mind

- **Stage 2 inherits stage 1's mistakes.** It can only subdivide what stage 1 passes to it, and stage 1's
  human_made F1 varies a lot between tiles.
- **Cross-validation is optimistic.** Leave-one-tile-out CV scores only the clean pixels (building >= 50% or
  clearly infrastructure). Mixed pixels (10-50% building), which make up much of any town, are excluded from
  training and from scoring, so real accuracy is lower than the CV numbers. The abstain band (0.4-0.6) is a
  guess until a hand-labelled independent set exists.
- **Temporal mismatch.** Imagery is 2021, Overture is a later snapshot. The consensus mask and bare-soil
  filter reduce, but do not remove, labels for buildings built after 2021.
- **Go/no-go gate.** CV macro-F1 >= ~0.75 accepts the texture-feature baseline; otherwise more texture
  features, then a CNN (a separate decision). Current outcome: not accepted (0.736), see `v2/README.md`.

## Evaluation

`landcover evaluate --run runs/<id>` writes `evaluation/report.{json,md}` for the held-out tiles
(default) and aggregate for v1 runs. Independent-test-set metrics (`evaluation.test_set`, a GeoJSON with
`id` and `class` properties, kept separate from the training hand labels) are reported apart from
the WorldCover/Esri-agreement metrics. For stage 2 the `evaluation.test_set` hook in `builtup.yaml` is validated
and recorded, but no hand-labelled set exists yet and no command scores it.
