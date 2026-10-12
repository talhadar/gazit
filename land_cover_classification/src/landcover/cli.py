"""Command-line interface: plan-chips, build-dataset, train, predict."""

import logging
from pathlib import Path

import typer

from landcover.bundle import load_bundle
from landcover.classes import CLASS_NAMES, NODATA
from landcover.config import load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Sentinel-2 land cover classifier for MENA."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command("plan-chips")
def plan_chips_cmd(
    config: Path = typer.Option(..., "--config", "-c", exists=True),
    workers: int = typer.Option(8, "--workers", min=1, help="Parallel WorldCover reads."),
) -> None:
    """Draw the reproducible, stratified chip plan and write it as JSON."""
    from landcover import planetary
    from landcover.sampler import build_plan, write_plan

    cfg = load_config(config)
    if cfg.sampler is None:
        typer.echo("Error: the config has no [sampler] section", err=True)
        raise typer.Exit(1)
    lookup = planetary.WorldCoverFractions(
        planetary.open_catalog(cfg.stac_url), cfg.chip_size, cfg.sampler.min_land_fraction
    )
    plan = build_plan(cfg.sampler, cfg.seed, lookup, workers=workers)
    write_plan(plan, cfg.sampler.plan_path)

    summary = plan.summary
    typer.echo(f"Wrote {cfg.sampler.plan_path} ({summary['chips']} chips)")
    for name, counts in summary["strata"].items():
        typer.echo(f"  {name:<12} {counts['planned']:>5} / {counts['target']}")
    typer.echo("  splits: " + ", ".join(f"{k} {v}" for k, v in summary["per_split"].items()))
    typer.echo("Mean class fractions (planned vs uniform sampling):")
    fractions = summary["class_fractions"]
    for name in fractions["planned"]:
        typer.echo(
            f"  {name:<13} {fractions['planned'][name]:.3f}  vs  {fractions['uniform'][name]:.3f}"
        )
    short = [n for n, c in summary["strata"].items() if c["planned"] < c["target"]]
    if short:
        typer.echo("Warning: fewer chips than configured in: " + ", ".join(short), err=True)


@app.command("build-dataset")
def build_dataset_cmd(
    config: Path = typer.Option(..., "--config", "-c", exists=True),
    max_chips: int | None = typer.Option(None, "--max-chips", min=1, help="Build only this many chips."),
    pixels_per_class: int | None = typer.Option(
        None, "--pixels-per-class", min=1, help="Pixel cap per class, chip and date."
    ),
    max_pixels: int | None = typer.Option(None, "--max-pixels", min=1, help="Overall row cap."),
) -> None:
    """Stream chips from Planetary Computer and write the sampled-pixel Parquet table.

    Resumable: rerun the same command after an interruption to continue where it stopped.
    """
    from dataclasses import replace

    from landcover.dataset import build_dataset

    cfg = load_config(config)
    overrides = {
        "max_chips": max_chips,
        "pixels_per_class_per_chip": pixels_per_class,
        "max_pixels": max_pixels,
    }
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    try:
        summary = build_dataset(cfg)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"Wrote {cfg.table_path} ({summary.rows} pixels, {summary.table_mb:.0f} MB)")
    typer.echo(
        f"Chips: {summary.chips_planned} planned, {summary.chips_processed} processed "
        f"({summary.chips_short} with fewer than 2 clear dates), "
        f"{summary.chips_skipped_total} skipped"
    )
    for reason, ids in summary.chips_skipped.items():
        shown = ", ".join(ids[:10]) + (" ..." if len(ids) > 10 else "")
        typer.echo(f"  {reason}: {len(ids)} ({shown})")
    typer.echo("Pixels per class:")
    for cls, name in CLASS_NAMES.items():
        typer.echo(f"  {name:<13} {summary.per_class.get(cls, 0)}")
    typer.echo("Pixels per sub-region:")
    for name, n in sorted(summary.per_subregion.items()):
        typer.echo(f"  {name:<13} {n}")
    typer.echo("Pixels per season:")
    for name in ("DJF", "MAM", "JJA", "SON"):
        typer.echo(f"  {name:<13} {summary.per_season.get(name, 0)}")
    if summary.chips_skipped.get("failed"):
        typer.echo("Some chips failed; rerun the command to retry them.", err=True)
        raise typer.Exit(2)


@app.command()
def train(config: Path = typer.Option(..., "--config", "-c", exists=True)) -> None:
    """Train LightGBM on the pixel table and save a model bundle."""
    from landcover.train import train as run_training

    cfg = load_config(config)
    bundle = run_training(cfg)
    typer.echo(f"Saved model bundle {cfg.model_path} ({bundle.training['rows']} training rows)")


@app.command()
def predict(
    inputs: list[str] = typer.Argument(
        ..., help="GeoTIFF files, folders of GeoTIFFs, or glob patterns."
    ),
    model: Path = typer.Option(..., "--model", "-m", exists=True),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output .tif for a single input file, otherwise an output folder "
        "(files are named <input>_landcover.tif).",
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing outputs."),
    block_size: int = typer.Option(1024, "--block-size", min=64, help="Block edge in pixels."),
    offset: bool | None = typer.Option(
        None,
        "--offset/--no-offset",
        help="Force the +1000 reflectance offset on or off. Default: decide from the "
        "N0xxx baseline in the file name.",
    ),
) -> None:
    """Classify GeoTIFFs into uint8 land cover COGs on the same grids."""
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    from landcover.predict import (
        IncompatibleModelError,
        check_bundle_compatible,
        derive_output_path,
        expand_inputs,
        predict_file,
    )

    paths = expand_inputs(inputs)
    if not paths:
        typer.echo("Error: no GeoTIFFs match the given inputs", err=True)
        raise typer.Exit(1)

    is_tif = output.suffix.lower() in (".tif", ".tiff")
    single_file = len(paths) == 1 and is_tif
    if is_tif and not single_file:
        typer.echo("Error: several inputs need --output to be a folder, not a .tif file", err=True)
        raise typer.Exit(1)
    targets = [output] if single_file else [derive_output_path(p, output) for p in paths]
    if len(set(targets)) != len(targets):
        typer.echo("Error: inputs with the same file name would share an output", err=True)
        raise typer.Exit(1)

    bundle = load_bundle(model)
    try:
        check_bundle_compatible(bundle)
    except IncompatibleModelError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    failed: list[str] = []
    skipped = done = 0
    for input_path, target in zip(paths, targets, strict=True):
        if target.exists() and not overwrite:
            if single_file:
                typer.echo(f"Error: {target} already exists; pass --overwrite to replace it", err=True)
                raise typer.Exit(1)
            typer.echo(f"Skipping {input_path.name}: {target} exists (pass --overwrite)")
            skipped += 1
            continue
        with Progress(
            TextColumn(input_path.name),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("blocks"),
            TimeElapsedColumn(),
            TextColumn("ETA"),
            TimeRemainingColumn(),
        ) as bar:
            task = bar.add_task("predict", total=None)
            try:
                counts = predict_file(
                    input_path,
                    bundle,
                    target,
                    overwrite=overwrite,
                    block_size=block_size,
                    apply_offset=offset,
                    progress=lambda d, t: bar.update(task, completed=d, total=t),
                )
            except Exception as exc:  # one bad file must not abort the batch
                bar.stop()
                typer.echo(f"Error: {input_path.name}: {exc}", err=True)
                failed.append(input_path.name)
                continue
        done += 1
        total = sum(counts.values())
        typer.echo(f"Wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
        for code, name in {**CLASS_NAMES, NODATA: "no-data/cloud"}.items():
            typer.echo(f"  {code:>3} {name:<13} {100 * counts.get(code, 0) / total:5.1f}%")

    if len(paths) > 1:
        typer.echo(f"Done: {done} classified, {skipped} skipped, {len(failed)} failed")
    if failed:
        typer.echo("Failed: " + ", ".join(failed), err=True)
        raise typer.Exit(1)
