"""Typer command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .config import load_config
from .inspection import inspect_dataset
from .pipeline import generate_dataset
from .pipeline import generate_month as advance_month
from .validation import validate_dataset

app = typer.Typer(no_args_is_help=True, help="Generate coherent synthetic UK mortgage data.")


@app.command()
def generate(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True)],
    output: Annotated[Path, typer.Option()],
    overwrite: Annotated[
        bool, typer.Option(help="Replace the explicitly selected output directory.")
    ] = False,
) -> None:
    """Generate a partitioned historical backfill."""
    manifest = generate_dataset(load_config(config), output, overwrite, typer.echo)
    typer.echo(f"Completed: {manifest['row_counts']}")


@app.command("generate-month")
def generate_month_command(
    state_path: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    month: Annotated[str, typer.Option(help="Next calendar month in YYYY-MM form.")],
    format: Annotated[str, typer.Option()] = "csv",
) -> None:
    """Advance saved state exactly one month and emit a source-style CSV."""
    destination = advance_month(state_path, month, format)
    typer.echo(f"Wrote {destination}")


@app.command()
def validate(dataset: Annotated[Path, typer.Option(exists=True, file_okay=False)]) -> None:
    """Run critical invariants and write validation reports."""
    report = validate_dataset(dataset, write_report=True)
    typer.echo(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise typer.Exit(1)


@app.command()
def inspect(dataset: Annotated[Path, typer.Option(exists=True, file_okay=False)]) -> None:
    """Report distributions, lifecycle events, and reconciliations."""
    typer.echo(json.dumps(inspect_dataset(dataset), indent=2, default=str))


if __name__ == "__main__":
    app()
