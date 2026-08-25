"""Compact portfolio inspection using lazy Polars scans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from .validation import validate_dataset


def inspect_dataset(dataset: Path) -> dict[str, Any]:
    root = dataset / "historical_backfill"
    mortgages = pl.scan_parquet(str(root / "mortgage" / "**" / "*.parquet"))
    customers = pl.scan_parquet(str(root / "customer" / "**" / "*.parquet"))
    borrowers = pl.scan_parquet(str(root / "loan_borrower" / "**" / "*.parquet"))
    properties = pl.scan_parquet(str(root / "property" / "**" / "*.parquet"))
    performance = pl.scan_parquet(str(root / "monthly_performance" / "**" / "*.parquet"))
    defaults = pl.scan_parquet(str(root / "default_event" / "**" / "*.parquet"))
    recoveries = pl.scan_parquet(str(root / "recovery_cashflow" / "**" / "*.parquet"))
    headline = (
        mortgages.select(
            pl.len().alias("loan_count"),
            pl.col("original_loan_amount").mean().alias("average_original_balance"),
            pl.col("original_ltv").quantile(0.10).alias("ltv_p10"),
            pl.col("original_ltv").quantile(0.50).alias("ltv_p50"),
            pl.col("original_ltv").quantile(0.90).alias("ltv_p90"),
        )
        .collect()
        .row(0, named=True)
    )
    customer_count = customers.select(pl.len()).collect().item()
    joint_loans = (
        borrowers.filter(pl.col("borrower_role") == "JOINT")
        .select(pl.col("loan_id").n_unique())
        .collect()
        .item()
    )
    monthly = (
        performance.group_by("reporting_date")
        .agg(
            pl.len().alias("active_accounts"),
            pl.col("account_status")
            .is_in(["ARREARS_1", "ARREARS_2", "ARREARS_3_PLUS"])
            .mean()
            .alias("arrears_rate"),
            (pl.col("account_status") == "DEFAULT").mean().alias("default_rate"),
            (pl.col("account_status") == "CURED").sum().alias("cures"),
            pl.col("redemption_flag").sum().alias("redemptions"),
        )
        .sort("reporting_date")
        .collect()
    )
    result: dict[str, Any] = {
        **headline,
        "customer_count": customer_count,
        "joint_borrower_proportion": joint_loans / max(int(headline["loan_count"]), 1),
        "regional_distribution": properties.group_by("region")
        .len()
        .sort("len", descending=True)
        .collect()
        .to_dicts(),
        "product_distribution": mortgages.group_by("product_type")
        .len()
        .sort("len", descending=True)
        .collect()
        .to_dicts(),
        "monthly_metrics": monthly.to_dicts(),
        "cure_count": defaults.filter(pl.col("default_status") == "CURED")
        .select(pl.len())
        .collect()
        .item(),
        "redemption_count": performance.filter(pl.col("redemption_flag"))
        .select(pl.len())
        .collect()
        .item(),
        "recovery_totals": recoveries.group_by("cashflow_type")
        .agg(pl.col("cashflow_amount").sum())
        .collect()
        .to_dicts(),
        "validation": validate_dataset(dataset, write_report=False),
    }
    return result


def inspection_json(dataset: Path) -> str:
    return json.dumps(inspect_dataset(dataset), indent=2, default=str)
