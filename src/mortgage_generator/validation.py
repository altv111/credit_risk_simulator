"""Cross-table, temporal, financial, and domain validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def _float_stat(value: Any) -> float | None:
    return None if value is None else float(value)


def _files(dataset: Path, table: str) -> list[Path]:
    return sorted((dataset / "historical_backfill" / table).rglob("*.parquet"))


def _read(dataset: Path, table: str) -> pl.DataFrame:
    files = _files(dataset, table)
    if not files:
        raise FileNotFoundError(f"no Parquet files for {table}")
    return pl.read_parquet(files)


def validate_dataset(dataset: Path, write_report: bool = True) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: str) -> None:
        if not condition:
            failures.append({"rule": name, "severity": "CRITICAL", "detail": detail})

    mortgage = _read(dataset, "mortgage")
    borrower = _read(dataset, "loan_borrower")
    customer = _read(dataset, "customer")
    properties = _read(dataset, "property")
    defaults = _read(dataset, "default_event")
    recoveries = _read(dataset, "recovery_cashflow")
    primary = borrower.filter(pl.col("borrower_role") == "PRIMARY").group_by("loan_id").len()
    check(
        "one_primary_borrower",
        primary.height == mortgage.height and primary["len"].eq(1).all(),
        "each loan must have one primary",
    )
    check(
        "valid_borrower_customer",
        borrower["customer_id"].is_in(customer["customer_id"].implode()).all(),
        "borrower references unknown customer",
    )
    check(
        "valid_property",
        mortgage["property_id"].is_in(properties["property_id"].implode()).all(),
        "mortgage references unknown property",
    )
    check(
        "property_unique",
        mortgage["property_id"].n_unique() == mortgage.height,
        "a property secures multiple loans",
    )
    check(
        "application_before_origin",
        mortgage["application_date"].le(mortgage["origination_date"]).all(),
        "application after origination",
    )
    check(
        "origin_before_maturity",
        mortgage["origination_date"].lt(mortgage["maturity_date"]).all(),
        "invalid maturity",
    )
    check(
        "positive_originals",
        mortgage["original_loan_amount"].gt(0).all()
        and properties["original_valuation"].gt(0).all(),
        "non-positive amount",
    )
    mortgage_property = mortgage.join(
        properties.select("property_id", "original_valuation", "original_purchase_price"),
        on="property_id",
    )
    ltv_error = _float_stat(
        (
            mortgage_property["original_loan_amount"] / mortgage_property["original_valuation"]
            - mortgage_property["original_ltv"]
        )
        .abs()
        .max()
    )
    check(
        "ltv_reconciliation",
        bool(ltv_error is not None and ltv_error < 1e-9),
        f"maximum LTV error {ltv_error}",
    )
    deposit_error = _float_stat(
        (
            mortgage_property["original_purchase_price"]
            - mortgage_property["original_loan_amount"]
            - mortgage_property["deposit_amount"]
        )
        .abs()
        .max()
    )
    check(
        "deposit_reconciliation",
        bool(deposit_error is not None and deposit_error <= 0.01),
        f"maximum deposit error {deposit_error}",
    )
    check(
        "rates_valid",
        mortgage["initial_interest_rate"].is_between(0, 1).all()
        and mortgage["original_ltv"].is_between(0, 1.5).all(),
        "rate outside domain",
    )

    origin_lookup = mortgage.select("loan_id", "origination_date")
    previous: pl.DataFrame | None = None
    terminal_ids = pl.Series("loan_id", [], dtype=pl.String)
    performance_rows = 0
    monthly_files = _files(dataset, "monthly_performance")
    monthly_directories = sorted({path.parent for path in monthly_files})
    for directory in monthly_directories:
        frame = pl.read_parquet(sorted(directory.glob("*.parquet")))
        performance_rows += frame.height
        check(
            "unique_monthly_record",
            frame.select("loan_id", "reporting_date").n_unique() == frame.height,
            f"duplicate in {directory}",
        )
        dated = frame.join(origin_lookup, on="loan_id", how="left")
        check(
            "not_before_origination",
            dated["reporting_date"].ge(dated["origination_date"]).all(),
            f"pre-origination record in {directory}",
        )
        check(
            "nonnegative_balance",
            (_float_stat(frame["closing_balance"].min()) or 0.0) >= -0.01,
            f"negative balance in {directory}",
        )
        component_error = _float_stat(
            (frame["actual_payment"] - frame["principal_paid"] - frame["interest_paid"]).abs().max()
        )
        check(
            "payment_components",
            bool(component_error is not None and component_error <= 0.03),
            f"component error {component_error} in {directory}",
        )
        normal = frame.filter(~pl.col("account_status").is_in(["CLOSED", "WRITTEN_OFF"]))
        balance_error = _float_stat(
            (normal["opening_balance"] - normal["principal_paid"] - normal["closing_balance"])
            .abs()
            .max()
        )
        check(
            "balance_reconciliation",
            bool(balance_error is None or balance_error <= 0.03),
            f"balance error {balance_error} in {directory}",
        )
        check(
            "performance_rates_valid",
            frame["current_interest_rate"].is_between(0, 1).all(),
            f"invalid rate in {directory}",
        )
        if previous is not None:
            continuity = frame.join(previous, on="loan_id", how="inner")
            opening_error = _float_stat(
                (continuity["opening_balance"] - continuity["prior_closing"]).abs().max()
            )
            check(
                "opening_continuity",
                bool(opening_error is None or opening_error <= 0.03),
                f"opening error {opening_error} in {directory}",
            )
        if terminal_ids.len() > 0:
            reactivated = frame.filter(pl.col("loan_id").is_in(terminal_ids.implode())).height
            check(
                "no_reactivation",
                reactivated == 0,
                f"{reactivated} terminal loans reactivated in {directory}",
            )
        new_terminal = frame.filter(
            pl.col("account_status").is_in(["REDEEMED", "CLOSED", "WRITTEN_OFF"])
        )["loan_id"]
        terminal_ids = pl.concat([terminal_ids, new_terminal]).unique()
        previous = frame.select("loan_id", pl.col("closing_balance").alias("prior_closing"))

    if defaults.height:
        check(
            "default_after_origin",
            defaults.join(origin_lookup, on="loan_id")["default_date"]
            .ge(defaults.join(origin_lookup, on="loan_id")["origination_date"])
            .all(),
            "default precedes origination",
        )
        performance_keys = pl.scan_parquet([str(path) for path in monthly_files]).select(
            "loan_id", pl.col("reporting_date").alias("default_date")
        )
        matching = (
            defaults.lazy()
            .join(performance_keys, on=["loan_id", "default_date"], how="inner")
            .collect()
        )
        check(
            "default_has_performance",
            matching.height == defaults.height,
            "default lacks same-month performance",
        )
        cured = defaults.filter(pl.col("default_status") == "CURED")
        check(
            "valid_cure_date",
            cured["cure_date"].is_not_null().all()
            and (cured["cure_date"] > cured["default_date"]).all(),
            "invalid cure date",
        )
        possessed = defaults.filter(pl.col("possession_date").is_not_null())
        check(
            "possession_order",
            (possessed["possession_date"] > possessed["default_date"]).all(),
            "possession not after default",
        )
        closed = defaults.filter(pl.col("closure_date").is_not_null())
        check(
            "closure_order",
            (closed["closure_date"] >= closed["possession_date"]).all(),
            "closure before possession",
        )
    if recoveries.height:
        recovery_dates = recoveries.join(
            defaults.select("default_event_id", "default_date"), on="default_event_id"
        )
        check(
            "recovery_after_default",
            (recovery_dates["cashflow_date"] > recovery_dates["default_date"]).all(),
            "cash flow not after default",
        )
    report: dict[str, Any] = {
        "status": "PASS" if not failures else "FAIL",
        "critical_failure_count": len(failures),
        "failures": failures,
        "metrics": {
            "mortgage_count": mortgage.height,
            "customer_count": customer.height,
            "monthly_performance_rows": performance_rows,
            "default_event_count": defaults.height,
            "recovery_cashflow_count": recoveries.height,
        },
        "tolerances": {"money_reconciliation": 0.03, "material_negative_balance": -0.01},
    }
    if write_report:
        directory = dataset / "validation"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "validation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        summary = (
            f"Validation {report['status']}: {len(failures)} critical failure(s); "
            f"{performance_rows:,} performance rows checked.\n"
        )
        if failures:
            summary += "\n".join(f"- {item['rule']}: {item['detail']}" for item in failures) + "\n"
        (directory / "validation_summary.txt").write_text(summary, encoding="utf-8")
    return report
