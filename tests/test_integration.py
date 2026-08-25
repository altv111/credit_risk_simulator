from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest

from mortgage_generator.config import PortfolioConfig
from mortgage_generator.pipeline import generate_dataset, generate_month
from mortgage_generator.schemas import SCHEMAS
from mortgage_generator.validation import validate_dataset


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("portfolio") / "dataset"
    config = PortfolioConfig(
        mortgage_count=300,
        months=12,
        origination_window_months=3,
        seed=814,
        arrears_hazard_multiplier=3.5,
        cure_hazard_multiplier=1.8,
        annual_redemption_rate=0.12,
    )
    generate_dataset(config, output, progress=lambda _: None)
    return output


def test_referential_integrity_and_validation(generated: Path) -> None:
    report = validate_dataset(generated, write_report=False)
    assert report["status"] == "PASS"
    assert report["metrics"]["monthly_performance_rows"] > 900
    mortgage = pl.read_parquet(generated / "historical_backfill/mortgage")
    borrower = pl.read_parquet(generated / "historical_backfill/loan_borrower")
    properties = pl.read_parquet(generated / "historical_backfill/property")
    assert (
        borrower.filter(pl.col("borrower_role") == "PRIMARY")["loan_id"].n_unique()
        == mortgage.height
    )
    assert mortgage["property_id"].is_in(properties["property_id"].implode()).all()


def test_schema_stability(generated: Path) -> None:
    root = generated / "historical_backfill"
    for table_name, expected in SCHEMAS.items():
        files = sorted((root / table_name).rglob("*.parquet"))
        assert files
        for path in files:
            assert pq.read_schema(path).remove_metadata() == expected.remove_metadata()


def test_temporal_continuity_and_lifecycle_events(generated: Path) -> None:
    files = sorted((generated / "historical_backfill/monthly_performance").rglob("*.parquet"))
    history = pl.read_parquet(files).sort("loan_id", "reporting_date")
    continuity = history.with_columns(
        pl.col("closing_balance").shift(1).over("loan_id").alias("prior")
    )
    continuation = continuity.filter(pl.col("prior").is_not_null())
    assert (continuation["opening_balance"] - continuation["prior"]).abs().max() <= 0.03
    assert history.filter(pl.col("account_status").str.starts_with("ARREARS")).height > 0
    assert history.filter(pl.col("account_status") == "DEFAULT").height > 0
    assert history.filter(pl.col("redemption_flag")).height > 0
    defaults = pl.read_parquet(generated / "historical_backfill/default_event")
    recoveries = pl.read_parquet(generated / "historical_backfill/recovery_cashflow")
    assert defaults.height > 0
    assert defaults.filter(pl.col("default_status") == "CURED").height > 0
    assert recoveries.height > 0


def test_incremental_month_and_reject_skipped_month(generated: Path) -> None:
    state_path = generated / "state/latest"
    with pytest.raises(ValueError):
        generate_month(state_path, "2030-01")
    destination = generate_month(state_path, "2026-01")
    assert destination.exists()
    inbound = pl.read_csv(destination)
    assert inbound.height > 0
    assert inbound["reporting_date"].n_unique() == 1


def test_same_seed_has_identical_logical_checksums(tmp_path: Path) -> None:
    config = PortfolioConfig(mortgage_count=30, months=4, origination_window_months=1, seed=991)
    first = generate_dataset(config, tmp_path / "first", progress=lambda _: None)
    second = generate_dataset(config, tmp_path / "second", progress=lambda _: None)
    assert first["logical_data_checksums"] == second["logical_data_checksums"]
