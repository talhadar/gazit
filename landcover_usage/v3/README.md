# v3: bbox → v2 predict command

Local web tool. Load a monthly composite, draw a bbox on it, copy the `v2/run.sh predict … --window` command
for a single-image prediction of just that box. v3 only builds the command; v2 does the prediction.

```bash
v3/run.sh [data/composites/36RXV/36RXV_202001.tif] [--port 8765] [--no-browser]
PYTHONPATH=v3/src uv run pytest v3/tests -q
```

Pick the composite and the trained v2 run (`runs/v2_*`) in the header. Drag = draw box, wheel = zoom,
shift/right-drag = pan, double-click = fit. Window numbers are editable. Box coordinates are full-resolution
pixels (the preview is an overview, so fine-tune the numbers if you need exact edges).

## Refine run and the building-probability layer

Next to **v2 run** there is a **refine run** selector listing the stage-2 runs (`runs/v2b_*`, manifest kind
`builtup_stage2`). Leave it on *none* and the command is exactly as before; pick one and `--refine-run runs/v2b_…`
is added to the copied command (the stage-2 run must have been trained for the chosen v2 run, otherwise `predict`
refuses it).

v3 still does not predict. Once you have run the copied command, pick the same composite and refine run, and the
**layer** selector lists the results found in `<stage-2 run>/predictions_refined/` for that composite (a window or
the full image): **P(building)** (blue = other human-made, red = building, transparent where stage 2 did not run) or
the **refined classes** (its own colour map, codes 4 and 5 included). The layer is drawn over the preview at the
window's position, so you can zoom into a town you know and compare it with the true-colour image.
