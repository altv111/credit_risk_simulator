"""Correlated customer and loan-borrower generation."""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import PortfolioConfig
from .constants import REGIONS
from .random import rng_for, stable_ids


def generate_customers(
    config: PortfolioConfig,
    loan_ids: np.ndarray,
    loan_regions: np.ndarray,
    origination_dates: np.ndarray,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, np.ndarray]]:
    """Generate people and borrower snapshots with shared latent financial strength."""
    rng = rng_for(config.seed, 20)
    n = config.mortgage_count
    joint = rng.random(n) < config.joint_borrower_probability
    borrower_loan_index = np.concatenate((np.arange(n), np.flatnonzero(joint)))
    roles = np.concatenate((np.full(n, "PRIMARY"), np.full(joint.sum(), "JOINT")))
    count = borrower_loan_index.size
    customer_ids = stable_ids("CUS", count)

    household_strength = np.clip(rng.normal(0.0, 1.0, n), -2.8, 2.8)
    individual_strength = np.clip(
        household_strength[borrower_loan_index] * 0.72 + rng.normal(0, 0.69, count), -3, 3
    )
    age = np.clip(np.rint(42 + 5 * individual_strength + rng.normal(0, 10, count)), 21, 68)
    origin_year = origination_dates.astype("datetime64[Y]").astype(int) + 1970
    birth_year = (origin_year[borrower_loan_index] - age).astype(np.int16)
    employed_probability = np.clip(0.83 + 0.055 * individual_strength, 0.55, 0.97)
    roll = rng.random(count)
    employment = np.where(
        roll < employed_probability,
        "EMPLOYED",
        np.where(roll < employed_probability + 0.11, "SELF_EMPLOYED", "OTHER"),
    )
    income = np.exp(10.45 + 0.47 * individual_strength + rng.normal(0, 0.28, count))
    income *= np.where(employment == "OTHER", 0.58, 1.0)
    income = np.round(np.clip(income, 12_000, 250_000), 2)
    credit_score = np.clip(
        np.rint(665 + 58 * individual_strength + rng.normal(0, 28, count)), 350, 850
    ).astype(np.int16)
    debt_ratio = np.clip(0.25 - 0.055 * individual_strength + rng.normal(0, 0.08, count), 0, 0.62)
    existing_debt = np.round(income * debt_ratio, 2)
    commitments = np.round(existing_debt * rng.uniform(0.018, 0.045, count), 2)
    existing = rng.random(count) < np.clip(0.38 + 0.08 * individual_strength, 0.15, 0.7)
    since_days = rng.integers(90, 3650, count)
    customer_since = origination_dates[borrower_loan_index] - since_days.astype("timedelta64[D]")
    regions = loan_regions[borrower_loan_index]
    # Coarse, deliberately non-address PII sectors.
    region_codes = {region: index for index, region in enumerate(REGIONS)}
    sectors = np.array(
        [f"SYN-{region_codes[region]:02d}-{i % 20:02d}" for i, region in enumerate(regions)]
    )

    customer = pl.DataFrame(
        {
            "customer_id": customer_ids,
            "birth_year": birth_year,
            "region": regions,
            "postcode_sector": sectors,
            "employment_status": employment,
            "customer_since_date": customer_since,
            "existing_customer_flag": existing,
        }
    )
    borrower = pl.DataFrame(
        {
            "loan_id": loan_ids[borrower_loan_index],
            "customer_id": customer_ids,
            "borrower_role": roles,
            "income_at_origination": income,
            "employment_status_at_origination": employment,
            "credit_score_at_origination": credit_score,
            "existing_debt_at_origination": existing_debt,
            "monthly_commitments_at_origination": commitments,
        }
    )
    household_income = np.bincount(borrower_loan_index, weights=income, minlength=n)
    primary_credit = credit_score[:n].astype(float)
    return (
        customer,
        borrower,
        {
            "financial_strength": household_strength,
            "household_income": household_income,
            "primary_credit_score": primary_credit,
            "joint_flag": joint,
        },
    )
