"""Top-level historical and incremental generation workflows."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from .config import PortfolioConfig
from .customers import generate_customers
from .macro import generate_macro, macro_for_loans, month_end
from .manifest import write_manifest
from .mortgages import generate_contracts
from .performance import event_frames, initialise_state, simulate_month
from .properties import generate_properties
from .validation import validate_dataset
from .writers import DatasetWriter, load_state, save_state

Progress = Callable[[str], None]


def _prepare_output(output: Path, overwrite: bool) -> None:
    resolved = output.resolve()
    if resolved.exists():
        if not overwrite:
            raise FileExistsError(
                f"output already exists: {resolved}; pass --overwrite to replace it"
            )
        # The explicitly supplied output is the only deletion target.
        shutil.rmtree(resolved)
    (resolved / "inbound").mkdir(parents=True)
    (resolved / "validation").mkdir(parents=True)


def _valuation_frame(
    property_data: dict[str, np.ndarray],
    date: np.datetime64 | np.ndarray,
    hpi: np.ndarray,
    original_hpi: np.ndarray,
    valuation_type: str,
) -> pl.DataFrame:
    amount = property_data["original_valuation"].astype(float) * hpi / original_hpi
    dates = np.full(hpi.size, date) if np.ndim(date) == 0 else date
    return pl.DataFrame(
        {
            "property_id": property_data["property_id"],
            "valuation_date": dates,
            "valuation_amount": np.round(amount, 2),
            "valuation_type": np.full(hpi.size, valuation_type),
            "hpi_index_used": hpi,
            "valuation_confidence": np.full(
                hpi.size, 1.0 if valuation_type == "ORIGINAL" else 0.82
            ),
        }
    )


def generate_dataset(
    config: PortfolioConfig,
    output: Path,
    overwrite: bool = False,
    progress: Progress = print,
) -> dict[str, object]:
    started = time.perf_counter()
    _prepare_output(output, overwrite)
    writer = DatasetWriter(output, config.target_rows_per_file)
    progress(f"Generating {config.mortgage_count:,} correlated mortgages")
    properties, property_data = generate_properties(config)
    mortgages, contract_data = generate_contracts(config, property_data)
    customers, borrowers, borrower_data = generate_customers(
        config, contract_data["loan_id"], property_data["region"], contract_data["origination_date"]
    )
    borrower_loan_idx = np.concatenate(
        (np.arange(config.mortgage_count), np.flatnonzero(borrower_data["joint_flag"]))
    )
    commitments = np.bincount(
        borrower_loan_idx,
        weights=borrowers["monthly_commitments_at_origination"].to_numpy(),
        minlength=config.mortgage_count,
    )
    income_multiple = contract_data["original_balance"] / np.maximum(
        borrower_data["household_income"], 1
    )
    mortgages = mortgages.with_columns(pl.Series("income_multiple", income_multiple))
    macro = generate_macro(config)
    orig_month_index = (
        contract_data["origination_date"].astype("datetime64[M]")
        - np.datetime64(config.simulation_start, "M")
    ).astype(int)
    actual_origin_macro = {
        key: np.empty(config.mortgage_count) for key in ("house_price_index", "base_rate")
    }
    for offset in np.unique(orig_month_index):
        mask = orig_month_index == offset
        values = macro_for_loans(config, int(offset), property_data["region_idx"][mask].astype(int))
        actual_origin_macro["house_price_index"][mask] = values["house_price_index"]
        actual_origin_macro["base_rate"][mask] = values["base_rate"]
    state_data = {
        **property_data,
        **contract_data,
        **borrower_data,
        "monthly_commitments": commitments,
        "original_hpi": actual_origin_macro["house_price_index"],
        "rate_margin": np.clip(
            contract_data["initial_rate"] - actual_origin_macro["base_rate"], 0.012, 0.045
        ),
    }
    for name, frame in (
        ("customer", customers),
        ("loan_borrower", borrowers),
        ("property", properties),
        ("mortgage", mortgages),
        ("macro_observation", macro),
    ):
        writer.write(name, frame)
    original_valuations = _valuation_frame(
        property_data,
        contract_data["origination_date"],
        actual_origin_macro["house_price_index"],
        actual_origin_macro["house_price_index"],
        "ORIGINAL",
    )
    years = np.unique(contract_data["origination_date"].astype("datetime64[Y]").astype(int) + 1970)
    for year in years:
        mask = contract_data["origination_date"].astype("datetime64[Y]").astype(int) + 1970 == year
        writer.write(
            "property_valuation",
            original_valuations.filter(pl.Series(mask)),
            f"valuation_year={year}",
        )

    state = initialise_state(config, state_data)
    for month_index in range(config.months):
        performance = simulate_month(config, state, month_index)
        date = month_end(config.simulation_start, month_index)
        date_string = str(date)
        writer.write(
            "monthly_performance",
            performance,
            f"reporting_year={date_string[:4]}/reporting_month={date_string[5:7]}",
        )
        if month_index == config.months - 1 and month_index > 0:
            current_macro = macro_for_loans(
                config, month_index, property_data["region_idx"].astype(int)
            )
            indexed = _valuation_frame(
                property_data,
                date,
                current_macro["house_price_index"],
                state["original_hpi"],
                "INDEXED_HPI",
            )
            writer.write("property_valuation", indexed, f"valuation_year={date_string[:4]}")
        progress(
            f"Month {month_index + 1:02d}/{config.months}: {performance.height:,} rows, "
            f"{state['event_loan_index'].size:,} defaults to date"
        )
    defaults, recoveries = event_frames(state)
    writer.write("default_event", defaults)
    writer.write("recovery_cashflow", recoveries)
    save_state(state, config, output / "state" / "latest")
    report = validate_dataset(output, write_report=True)
    if report["status"] != "PASS":
        raise RuntimeError(f"critical validation failed; see {output / 'validation'}")
    manifest = write_manifest(
        output,
        config,
        dict(writer.row_counts),
        dict(writer.file_counts),
        writer.checksums(),
        str(report["status"]),
        time.perf_counter() - started,
    )
    return manifest


def generate_month(state_path: Path, month: str, output_format: str = "csv") -> Path:
    config, state = load_state(state_path)
    expected = month_end(config.simulation_start, int(state["simulation_month_index"][0]))
    requested = np.datetime64(f"{month}-01", "M")
    if requested != expected.astype("datetime64[M]"):
        raise ValueError(
            f"requested month {month}; next deterministic month is {str(expected)[:7]}"
        )
    frame = simulate_month(config, state)
    dataset_root = state_path.parent.parent
    inbound = dataset_root / "inbound"
    inbound.mkdir(parents=True, exist_ok=True)
    if output_format.lower() != "csv":
        raise ValueError("incremental mode currently supports --format csv")
    destination = inbound / f"monthly_performance_{month.replace('-', '_')}.csv"
    if destination.exists():
        raise FileExistsError(f"inbound file already exists: {destination}")
    frame.write_csv(destination)
    save_state(state, config, state_path)
    return destination
