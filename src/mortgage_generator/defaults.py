"""State transition helpers for arrears and default hazards."""

from __future__ import annotations

import numpy as np

from .random import logistic


def missed_payment_probability(
    strength: np.ndarray,
    credit_score: np.ndarray,
    current_ltv: np.ndarray,
    payment_to_income: np.ndarray,
    unemployment_rate: np.ndarray,
    rate_shock: np.ndarray,
    previous_arrears: np.ndarray,
    multiplier: float,
) -> np.ndarray:
    score = (
        -5.0
        - 0.55 * strength
        - 0.0045 * (credit_score - 650)
        + 1.8 * np.maximum(current_ltv - 0.75, 0)
        + 3.0 * np.maximum(payment_to_income - 0.22, 0)
        + 12.0 * np.maximum(unemployment_rate - 0.04, 0)
        + 11.0 * np.maximum(rate_shock, 0)
        + 0.50 * previous_arrears
    )
    return np.clip(logistic(score) * multiplier, 0.001, 0.65)


def cure_probability(
    strength: np.ndarray, arrears_bucket: np.ndarray, multiplier: float
) -> np.ndarray:
    return np.clip(
        logistic(-0.25 + 0.55 * strength - 0.55 * arrears_bucket) * multiplier, 0.03, 0.80
    )


def default_probability(
    strength: np.ndarray, current_ltv: np.ndarray, arrears_bucket: np.ndarray
) -> np.ndarray:
    return np.clip(
        logistic(-2.3 - 0.35 * strength + 1.2 * (current_ltv - 0.8) + 0.45 * (arrears_bucket - 3)),
        0.04,
        0.55,
    )
