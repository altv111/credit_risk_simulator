"""Run manifest construction."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .config import PortfolioConfig
from .macro import month_end
from .schemas import SCHEMAS


def write_manifest(
    output: Path,
    config: PortfolioConfig,
    row_counts: dict[str, int],
    file_counts: dict[str, int],
    checksums: dict[str, str],
    validation_status: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "generator_version": __version__,
        "configuration_hash": config.configuration_hash,
        "random_seed": config.seed,
        "generation_timestamp": datetime.now(UTC).isoformat(),
        "simulation_start_date": config.simulation_start.isoformat(),
        "simulation_end_date": str(month_end(config.simulation_start, config.months - 1)),
        "simulation_end_month_index": config.months - 1,
        "tables": sorted(row_counts),
        "row_counts": row_counts,
        "file_counts": file_counts,
        "schemas": {name: str(schema) for name, schema in SCHEMAS.items()},
        "output_paths": {name: str(output / "historical_backfill" / name) for name in row_counts},
        "logical_data_checksums": checksums,
        "validation_status": validation_status,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "checksum_note": (
            "Checksums cover deterministic logical Arrow streams; Parquet bytes may contain "
            "implementation metadata."
        ),
    }
    directory = output / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
