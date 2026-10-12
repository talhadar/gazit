"""Command-line interface: build-dataset, train, predict."""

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


@app.command("build-dataset")
def build_dataset_cmd(config: Path = typer.Option(..., "--config", "-c", exists=True)) -> None:
    """Stream chips from Planetary Computer and write the sampled-pixel Parquet table."""
    from landcover.dataset import build_dataset

    cfg = load_config(config)
    counts = build_dataset(cfg)
    typer.echo(f"Wrote {cfg.table_path} ({sum(counts.values())} pixels)")
    for cls, name in CLASS_NAMES.items():
        typer.echo(f"  {name:<13} {counts.get(cls, 0)}")


@app.command()
def train(config: Path = typer.Option(..., "--config", "-c", exists=True)) -> None:
    """Train LightGBM on the pixel table and save a model bundle."""
    from landcover.train import train as run_training

    cfg = load_config(config)
    bundle = run_training(cfg)
    typer.echo(f"Saved model bundle {cfg.model_path} ({bundle.training['rows']} training rows)")


@app.command()
def predict(
    input_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    model: Path = typer.Option(..., "--model", "-m", exists=True),
    output: Path = typer.Option(..., "--output", "-o"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output."),
    block_size: int = typer.Option(1024, "--block-size", min=64, help="Block edge in pixels."),
) -> None:
    """Classify one GeoTIFF into a uint8 land cover COG on the same grid."""
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    from landcover.predict import predict_file

    if output.exists() and not overwrite:
        typer.echo(f"Error: {output} already exists; pass --overwrite to replace it", err=True)
        raise typer.Exit(1)

    with Progress(
        TextColumn("Classifying"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("blocks"),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    ) as bar:
        task = bar.add_task("predict", total=None)
        counts = predict_file(
            input_path,
            load_bundle(model),
            output,
            overwrite=overwrite,
            block_size=block_size,
            progress=lambda done, total: bar.update(task, completed=done, total=total),
        )
    total = sum(counts.values())
    typer.echo(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    for code, name in {**CLASS_NAMES, NODATA: "no-data/cloud"}.items():
        typer.echo(f"  {code:>3} {name:<13} {100 * counts.get(code, 0) / total:5.1f}%")
