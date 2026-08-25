"""Deterministic synthetic macroeconomic history."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from .config import PortfolioConfig
from .constants import REGIONS


def month_end(start: date, offset: int) -> np.datetime64:
    month = np.datetime64(start, "M") + np.timedelta64(offset, "M")
    result = (month + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D")
    return np.datetime64(result, "D")


def macro_values(
    month_index: np.ndarray, region_index: np.ndarray, horizon_months: int
) -> dict[str, np.ndarray]:
    """Plausible stylised path: stable, rate shock/downturn, then partial recovery."""
    t = month_index.astype(float)
    horizon = max(horizon_months - 1, 11)
    # Scales phase lengths naturally for both 12- and 60-month configurations.
    shock = np.clip((t - 0.18 * horizon) / max(0.30 * horizon, 1), 0, 1)
    recovery = np.clip((t - 0.62 * horizon) / max(0.30 * horizon, 1), 0, 1)
    regional = (region_index.astype(float) - 5.5) / 1000
    base = 0.0075 + 0.040 * shock - 0.015 * recovery
    unemployment = 0.040 + 0.020 * shock - 0.010 * recovery + regional
    inflation = 0.021 + 0.045 * shock - 0.035 * recovery
    income_growth = 0.030 - 0.014 * shock + 0.010 * recovery
    # HPI peaks, declines around 8%, then recovers around half the loss.
    hpi = 100.0 * (1 + 0.0025 * np.minimum(t, 0.25 * horizon))
    hpi *= 1 - 0.085 * shock + 0.045 * recovery
    hpi *= 1 + regional * 2.0
    return {
        "unemployment_rate": np.clip(unemployment, 0.02, 0.15),
        "house_price_index": np.clip(hpi, 70, 140),
        "base_rate": np.clip(base, 0, 0.10),
        "mortgage_rate_index": np.clip(base + 0.0175, 0.01, 0.13),
        "inflation_rate": np.clip(inflation, -0.01, 0.12),
        "income_growth_rate": np.clip(income_growth, -0.05, 0.10),
    }


def generate_macro(config: PortfolioConfig, months: int | None = None) -> pl.DataFrame:
    count = config.months if months is None else months
    month_idx = np.repeat(np.arange(count), len(REGIONS))
    region_idx = np.tile(np.arange(len(REGIONS)), count)
    values = macro_values(month_idx, region_idx, count)
    dates = np.repeat(
        np.array([month_end(config.simulation_start, i) for i in range(count)]), len(REGIONS)
    )
    return pl.DataFrame(
        {
            "reporting_date": dates,
            "region": REGIONS[region_idx],
            "scenario_id": np.full(month_idx.size, config.scenario_id),
            **values,
        }
    )


def macro_for_loans(
    config: PortfolioConfig, month_index: int, region_idx: np.ndarray
) -> dict[str, np.ndarray]:
    return macro_values(np.full(region_idx.size, month_index), region_idx, config.months)
