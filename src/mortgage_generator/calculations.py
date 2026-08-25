"""Mortgage financial calculations shared by generation and tests."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def scheduled_payment(
    balance: npt.NDArray[np.float64],
    annual_rate: npt.NDArray[np.float64],
    remaining_months: npt.NDArray[np.int32],
    interest_only: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Monthly contractual payment; rates are decimal annual rates."""
    monthly_rate = annual_rate / 12.0
    periods = np.maximum(remaining_months, 1)
    denominator = 1.0 - np.power(1.0 + monthly_rate, -periods)
    amortising = np.where(
        monthly_rate > 1e-10,
        balance * monthly_rate / np.maximum(denominator, 1e-12),
        balance / periods,
    )
    return np.where(interest_only, balance * monthly_rate, amortising)


def indexed_property_value(
    original_value: npt.NDArray[np.float64],
    current_hpi: npt.NDArray[np.float64],
    original_hpi: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    return original_value * current_hpi / original_hpi
