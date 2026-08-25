"""Internally consistent mortgage contract generation."""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import PortfolioConfig
from .random import rng_for, stable_ids


def _month_end(months: np.ndarray) -> np.ndarray:
    return (months.astype("datetime64[M]") + np.timedelta64(1, "M")).astype(
        "datetime64[D]"
    ) - np.timedelta64(1, "D")


def generate_contracts(
    config: PortfolioConfig,
    property_data: dict[str, np.ndarray],
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    rng = rng_for(config.seed, 11)
    n = config.mortgage_count
    loan_ids = stable_ids("LON", n)
    start_month = np.datetime64(config.simulation_start, "M")
    offsets = (
        rng.integers(0, config.origination_window_months + 1, n)
        if config.origination_window_months
        else np.zeros(n, dtype=int)
    )
    origination_month = start_month + offsets.astype("timedelta64[M]")
    origination = _month_end(origination_month)
    application = origination - rng.integers(14, 91, n).astype("timedelta64[D]")
    term = rng.choice(np.array([180, 240, 300, 360], dtype=np.int16), n, p=[0.10, 0.25, 0.37, 0.28])
    maturity = _month_end(origination_month + term.astype("timedelta64[M]"))
    purpose = rng.choice(np.array(["PURCHASE", "REMORTGAGE"]), n, p=[0.76, 0.24])
    occupancy = np.where(
        rng.random(n) < config.buy_to_let_probability, "BUY_TO_LET", "OWNER_OCCUPIED"
    )
    repayment = np.where(
        rng.random(n) < config.interest_only_probability, "INTEREST_ONLY", "REPAYMENT"
    )
    rate_type = rng.choice(np.array(["FIXED", "TRACKER", "VARIABLE"]), n, p=[0.73, 0.17, 0.10])
    fixed_years = rng.choice(np.array([2, 3, 5]), n, p=[0.45, 0.12, 0.43])
    fixed_end = np.where(
        rate_type == "FIXED",
        _month_end(origination_month + (fixed_years * 12).astype("timedelta64[M]")),
        np.datetime64("NaT", "D"),
    ).astype("datetime64[D]")
    ltv_band = rng.choice(
        np.array([0.55, 0.65, 0.75, 0.85, 0.90, 0.95]), n, p=[0.08, 0.13, 0.26, 0.28, 0.18, 0.07]
    )
    ltv = np.clip(ltv_band + rng.normal(0, 0.012, n), 0.40, 0.95)
    valuation = property_data["original_valuation"].astype(float)
    balance = np.round(valuation * ltv / 100) * 100
    actual_ltv = balance / valuation
    deposit = np.maximum(property_data["purchase_price"].astype(float) - balance, 0)
    initial_rate = np.clip(
        0.024
        + 0.030 * (actual_ltv - 0.55)
        + (occupancy == "BUY_TO_LET") * 0.006
        + (rate_type != "FIXED") * 0.002
        + rng.normal(0, 0.0015, n),
        0.015,
        0.075,
    )
    product = np.where(
        rate_type == "FIXED",
        np.char.add(fixed_years.astype(str), "Y_FIXED"),
        np.where(rate_type == "TRACKER", "BASE_TRACKER", "STANDARD_VARIABLE"),
    )
    frame = pl.DataFrame(
        {
            "loan_id": loan_ids,
            "property_id": property_data["property_id"],
            "application_date": application,
            "origination_date": origination,
            "maturity_date": maturity,
            "original_loan_amount": balance,
            "deposit_amount": deposit,
            "mortgage_purpose": purpose,
            "occupancy_type": occupancy,
            "repayment_type": repayment,
            "interest_rate_type": rate_type,
            "product_type": product,
            "original_term_months": term,
            "initial_interest_rate": initial_rate,
            "fixed_rate_end_date": fixed_end,
            "original_ltv": actual_ltv,
            "income_multiple": np.zeros(n),
            "account_status": np.full(n, "ACTIVE"),
        }
    )
    return frame, {
        "loan_id": loan_ids,
        "origination_date": origination,
        "maturity_date": maturity,
        "original_term": term,
        "original_balance": balance,
        "initial_rate": initial_rate,
        "fixed_rate_end_date": fixed_end,
        "interest_rate_type": rate_type,
        "interest_only": repayment == "INTEREST_ONLY",
        "original_ltv": actual_ltv,
    }
