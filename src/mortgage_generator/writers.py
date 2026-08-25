"""Explicit-schema Parquet writers and deterministic simulation-state persistence."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .config import PortfolioConfig, save_config
from .schemas import SCHEMAS


class DatasetWriter:
    def __init__(self, root: Path, target_rows: int) -> None:
        self.root = root
        self.target_rows = target_rows
        self.row_counts: defaultdict[str, int] = defaultdict(int)
        self.file_counts: defaultdict[str, int] = defaultdict(int)
        self._directory_sequence: defaultdict[str, int] = defaultdict(int)
        self._hashes: dict[str, Any] = {}

    def write(
        self, table_name: str, frame: pl.DataFrame, partition: str | None = None
    ) -> list[Path]:
        schema = SCHEMAS[table_name].with_metadata(
            {b"generator": b"mortgage-risk-lab", b"classification": b"synthetic-educational"}
        )
        arrow = frame.to_arrow().cast(schema)
        directory = self.root / "historical_backfill" / table_name
        if partition:
            directory /= partition
        directory.mkdir(parents=True, exist_ok=True)
        hash_state = self._hashes.setdefault(table_name, hashlib.sha256())
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, schema.remove_metadata()) as stream:
            stream.write_table(arrow.replace_schema_metadata(None))
        hash_state.update(sink.getvalue().to_pybytes())
        paths: list[Path] = []
        chunks = max(1, (arrow.num_rows + self.target_rows - 1) // self.target_rows)
        for chunk_index in range(chunks):
            offset = chunk_index * self.target_rows
            table_chunk = arrow.slice(offset, self.target_rows)
            sequence = self._directory_sequence[str(directory)]
            self._directory_sequence[str(directory)] += 1
            path = directory / f"part-{sequence:05d}.parquet"
            pq.write_table(table_chunk, path, compression="zstd", version="2.6")
            paths.append(path)
        self.row_counts[table_name] += arrow.num_rows
        self.file_counts[table_name] += len(paths)
        return paths

    def checksums(self) -> dict[str, str]:
        return {name: value.hexdigest() for name, value in self._hashes.items()}


def save_state(state: dict[str, np.ndarray], config: PortfolioConfig, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "simulation_state.npz", **state)  # type: ignore[arg-type]
    save_config(config, path / "config.yaml")
    (path / "state_metadata.json").write_text(
        json.dumps(
            {
                "next_month_index": int(state["simulation_month_index"][0]),
                "configuration_hash": config.configuration_hash,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_state(path: Path) -> tuple[PortfolioConfig, dict[str, np.ndarray]]:
    from .config import load_config

    config = load_config(path / "config.yaml")
    with np.load(path / "simulation_state.npz", allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    return config, state
