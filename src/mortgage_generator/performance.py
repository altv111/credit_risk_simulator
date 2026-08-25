"""Vectorised, stateful monthly mortgage servicing simulation."""

from __future__ import annotations

import numpy as np
import polars as pl

from .calculations import indexed_property_value, scheduled_payment
from .config import PortfolioConfig
from .defaults import cure_probability, default_probability, missed_payment_probability
from .macro import macro_for_loans, month_end
from .random import rng_for
from .recoveries import append_cashflows


def initialise_state(config: PortfolioConfig, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = config.mortgage_count
    state = {key: np.array(value, copy=True) for key, value in data.items()}
    state.update(
        {
            "balance": data["original_balance"].astype(float).copy(),
            "status": np.full(n, "PENDING", dtype="U20"),
            "arrears": np.zeros(n),
            "arrears_bucket": np.zeros(n, dtype=np.int8),
            "remaining_term": data["original_term"].astype(np.int32).copy(),
            "current_rate": data["initial_rate"].astype(float).copy(),
            "default_age": np.zeros(n, dtype=np.int16),
            "current_event": np.full(n, -1, dtype=np.int64),
            "ever_arrears": np.zeros(n, dtype=np.int16),
            "simulation_month_index": np.array([0], dtype=np.int32),
            "event_loan_index": np.array([], dtype=np.int64),
            "event_default_date": np.array([], dtype="datetime64[D]"),
            "event_reason": np.array([], dtype="U30"),
            "event_balance": np.array([], dtype=float),
            "event_ead": np.array([], dtype=float),
            "event_property_value": np.array([], dtype=float),
            "event_ltv": np.array([], dtype=float),
            "event_status": np.array([], dtype="U20"),
            "event_cure_date": np.array([], dtype="datetime64[D]"),
            "event_possession_date": np.array([], dtype="datetime64[D]"),
            "event_closure_date": np.array([], dtype="datetime64[D]"),
            "event_write_off": np.array([], dtype=float),
            "recovery_event_index": np.array([], dtype=np.int64),
            "recovery_date": np.array([], dtype="datetime64[D]"),
            "recovery_type": np.array([], dtype="U30"),
            "recovery_amount": np.array([], dtype=float),
            "recovery_sequence": np.array([], dtype=np.int64),
        }
    )
    return state


def _append_defaults(
    state: dict[str, np.ndarray],
    loan_indices: np.ndarray,
    date: np.datetime64,
    property_value: np.ndarray,
) -> None:
    if loan_indices.size == 0:
        return
    first = state["event_loan_index"].size
    event_indices = np.arange(first, first + loan_indices.size)
    state["event_loan_index"] = np.concatenate((state["event_loan_index"], loan_indices))
    state["event_default_date"] = np.concatenate(
        (state["event_default_date"], np.full(loan_indices.size, date, dtype="datetime64[D]"))
    )
    reason = np.where(
        state["arrears_bucket"][loan_indices] >= 4, "PAYMENT_DEFAULT", "UNLIKELY_TO_PAY"
    )
    state["event_reason"] = np.concatenate((state["event_reason"], reason))
    balances = state["balance"][loan_indices]
    ead = balances + state["arrears"][loan_indices]
    state["event_balance"] = np.concatenate((state["event_balance"], balances))
    state["event_ead"] = np.concatenate((state["event_ead"], ead))
    state["event_property_value"] = np.concatenate(
        (state["event_property_value"], property_value[loan_indices])
    )
    state["event_ltv"] = np.concatenate(
        (state["event_ltv"], ead / np.maximum(property_value[loan_indices], 1))
    )
    state["event_status"] = np.concatenate(
        (state["event_status"], np.full(loan_indices.size, "OPEN", dtype="U20"))
    )
    nat = np.full(loan_indices.size, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    state["event_cure_date"] = np.concatenate((state["event_cure_date"], nat))
    state["event_possession_date"] = np.concatenate((state["event_possession_date"], nat))
    state["event_closure_date"] = np.concatenate((state["event_closure_date"], nat))
    state["event_write_off"] = np.concatenate(
        (state["event_write_off"], np.zeros(loan_indices.size))
    )
    state["current_event"][loan_indices] = event_indices


def simulate_month(
    config: PortfolioConfig,
    state: dict[str, np.ndarray],
    month_index: int | None = None,
) -> pl.DataFrame:
    """Advance state once and return only this reporting month's active records."""
    idx = int(state["simulation_month_index"][0]) if month_index is None else month_index
    reporting_date = month_end(config.simulation_start, idx)
    rng = rng_for(config.seed, 10_000 + idx)
    n = config.mortgage_count
    loan_index = np.arange(n)
    origin = state["origination_date"].astype("datetime64[D]")
    activate = (state["status"] == "PENDING") & (origin <= reporting_date)
    state["status"][activate] = "PERFORMING"
    was_cured = state["status"] == "CURED"
    state["status"][was_cured] = "PERFORMING"
    terminal = np.isin(state["status"], ["REDEEMED", "CLOSED", "WRITTEN_OFF"])
    active = (origin <= reporting_date) & ~terminal
    opening = state["balance"].copy()

    macro = macro_for_loans(config, idx, state["region_idx"].astype(int))
    original_hpi = state["original_hpi"]
    property_value = indexed_property_value(
        state["original_valuation"].astype(float), macro["house_price_index"], original_hpi
    )
    variable = state["interest_rate_type"] != "FIXED"
    fixed_expired = (state["interest_rate_type"] == "FIXED") & (
        state["fixed_rate_end_date"] <= reporting_date
    )
    reset = variable | fixed_expired
    state["current_rate"][reset] = np.clip(
        macro["base_rate"][reset] + state["rate_margin"][reset], 0.005, 0.12
    )
    sched = scheduled_payment(
        opening, state["current_rate"], state["remaining_term"], state["interest_only"]
    )
    sched[~active | np.isin(state["status"], ["DEFAULT", "POSSESSION"])] = 0
    monthly_income = np.maximum(state["household_income"] / 12, 1)
    current_ltv = opening / np.maximum(property_value, 1)
    pti = (sched + state["monthly_commitments"]) / monthly_income
    previous_bucket = state["arrears_bucket"].copy()
    eligible = active & np.isin(
        state["status"], ["PERFORMING", "ARREARS_1", "ARREARS_2", "ARREARS_3_PLUS"]
    )
    payment_holiday = eligible & (state["status"] == "PERFORMING") & (rng.random(n) < 0.002)
    sched[payment_holiday] = 0
    miss_p = missed_payment_probability(
        state["financial_strength"],
        state["primary_credit_score"],
        current_ltv,
        pti,
        macro["unemployment_rate"],
        state["current_rate"] - state["initial_rate"],
        previous_bucket.astype(float),
        config.arrears_hazard_multiplier,
    )
    missed = eligible & ~payment_holiday & (rng.random(n) < miss_p)
    cure_p = cure_probability(
        state["financial_strength"], previous_bucket.astype(float), config.cure_hazard_multiplier
    )
    cured_arrears = eligible & (previous_bucket > 0) & ~missed & (rng.random(n) < cure_p)
    actual = sched.copy()
    actual[missed] = sched[missed] * rng.uniform(0.0, 0.28, missed.sum())
    actual[cured_arrears] = sched[cured_arrears] + state["arrears"][cured_arrears]
    interest_due = opening * state["current_rate"] / 12
    interest_paid = np.minimum(actual, interest_due)
    principal_paid = np.maximum(actual - interest_paid, 0)
    principal_paid = np.minimum(principal_paid, opening)
    new_arrears = np.maximum(state["arrears"] + sched - actual, 0)
    new_arrears[cured_arrears] = 0
    state["balance"] = np.maximum(opening - principal_paid, 0)
    state["arrears"] = new_arrears
    bucket = np.clip(np.ceil(new_arrears / np.maximum(sched, 1)), 0, 6).astype(np.int8)
    bucket[sched == 0] = previous_bucket[sched == 0]
    state["arrears_bucket"] = bucket
    state["ever_arrears"] += (bucket > 0).astype(np.int16)
    state["status"][eligible & (bucket == 0)] = "PERFORMING"
    state["status"][eligible & (bucket == 1)] = "ARREARS_1"
    state["status"][eligible & (bucket == 2)] = "ARREARS_2"
    state["status"][eligible & (bucket >= 3)] = "ARREARS_3_PLUS"

    default_candidates = eligible & (bucket >= 3)
    default_p = default_probability(state["financial_strength"], current_ltv, bucket.astype(float))
    new_default = default_candidates & (rng.random(n) < default_p)
    default_indices = loan_index[new_default]
    state["status"][new_default] = "DEFAULT"
    state["default_age"][new_default] = 0
    _append_defaults(state, default_indices, reporting_date, property_value)

    existing_default = active & np.isin(state["status"], ["DEFAULT", "POSSESSION"]) & ~new_default
    state["default_age"][existing_default] += 1
    default_cure = (
        existing_default
        & (state["status"] == "DEFAULT")
        & (state["default_age"] >= 2)
        & (rng.random(n) < np.clip(0.14 + 0.045 * state["financial_strength"], 0.025, 0.28))
    )
    cure_loans = loan_index[default_cure]
    cure_events = state["current_event"][cure_loans]
    state["status"][default_cure] = "CURED"
    state["arrears"][default_cure] = 0
    state["arrears_bucket"][default_cure] = 0
    state["event_status"][cure_events] = "CURED"
    state["event_cure_date"][cure_events] = reporting_date
    append_cashflows(
        state,
        cure_events,
        reporting_date,
        "CUSTOMER_REPAYMENT",
        np.minimum(state["event_ead"][cure_events] * 0.035, 4_000),
    )
    state["current_event"][cure_loans] = -1

    possession = (
        existing_default
        & (state["status"] == "DEFAULT")
        & (state["default_age"] >= 4)
        & (rng.random(n) < 0.28)
    )
    possession_loans = loan_index[possession]
    possession_events = state["current_event"][possession_loans]
    state["status"][possession] = "POSSESSION"
    state["event_status"][possession_events] = "POSSESSION"
    state["event_possession_date"][possession_events] = reporting_date
    append_cashflows(
        state,
        possession_events,
        reporting_date,
        "LEGAL_COST",
        -np.minimum(2500 + 0.002 * state["event_ead"][possession_events], 7500),
    )
    append_cashflows(
        state,
        possession_events,
        reporting_date,
        "PROPERTY_MAINTENANCE_COST",
        -np.minimum(750 + 0.001 * state["event_ead"][possession_events], 2500),
    )

    close_possession = active & (state["status"] == "POSSESSION") & (state["default_age"] >= 7)
    close_loans = loan_index[close_possession]
    close_events = state["current_event"][close_loans]
    sale_amount = np.minimum(
        property_value[close_loans] * 0.88, state["event_ead"][close_events] * 1.05
    )
    append_cashflows(state, close_events, reporting_date, "COLLATERAL_SALE", sale_amount)
    append_cashflows(
        state, close_events, reporting_date, "PROPERTY_SALE_COST", -sale_amount * 0.025
    )
    insured = close_events[state["event_ltv"][close_events] > 0.9]
    append_cashflows(
        state,
        insured,
        reporting_date,
        "INSURANCE_RECOVERY",
        np.minimum(state["event_ead"][insured] * 0.04, 8000),
    )
    gross_recovery = sale_amount * 0.975
    loss = np.maximum(state["event_ead"][close_events] - gross_recovery, 0)
    state["event_write_off"][close_events] = loss
    state["event_status"][close_events] = np.where(loss > 1, "WRITTEN_OFF", "CLOSED")
    state["event_closure_date"][close_events] = reporting_date
    state["status"][close_loans] = np.where(loss > 1, "WRITTEN_OFF", "CLOSED")
    state["balance"][close_loans] = 0
    state["current_event"][close_loans] = -1

    redeem_eligible = active & (state["status"] == "PERFORMING") & (idx > 1)
    redeem_p = 1 - (1 - config.annual_redemption_rate) ** (1 / 12)
    redeem = redeem_eligible & (rng.random(n) < redeem_p)
    mature = (
        active
        & (state["maturity_date"] <= reporting_date)
        & ~np.isin(state["status"], ["DEFAULT", "POSSESSION"])
    )
    redemption = redeem | mature
    redemption_reason = np.full(n, "", dtype="U20")
    redemption_reason[redeem] = "VOLUNTARY_REPAYMENT"
    redemption_reason[mature] = "MATURITY"
    payoff = opening[redemption]
    principal_paid[redemption] = payoff
    interest_paid[redemption] = interest_due[redemption]
    actual[redemption] = payoff + interest_due[redemption]
    state["balance"][redemption] = 0
    state["arrears"][redemption] = 0
    state["arrears_bucket"][redemption] = 0
    state["status"][redemption] = "REDEEMED"

    decrement = active & ~np.isin(
        state["status"], ["DEFAULT", "POSSESSION", "CLOSED", "WRITTEN_OFF"]
    )
    state["remaining_term"][decrement] = np.maximum(state["remaining_term"][decrement] - 1, 0)
    status_output = state["status"].copy()
    forbearance = active & (state["arrears_bucket"] >= 2) & (rng.random(n) < 0.16)
    restructure = active & np.isin(state["status"], ["DEFAULT", "CURED"]) & (rng.random(n) < 0.08)
    ingestion = np.datetime64(str(reporting_date) + "T02:00:00", "us")
    selected = np.flatnonzero(active)
    frame = pl.DataFrame(
        {
            "loan_id": state["loan_id"][selected],
            "reporting_date": np.full(selected.size, reporting_date),
            "opening_balance": np.round(opening[selected], 2),
            "closing_balance": np.round(state["balance"][selected], 2),
            "scheduled_payment": np.round(sched[selected], 2),
            "actual_payment": np.round(actual[selected], 2),
            "principal_paid": np.round(principal_paid[selected], 2),
            "interest_paid": np.round(interest_paid[selected], 2),
            "current_interest_rate": state["current_rate"][selected],
            "remaining_term_months": state["remaining_term"][selected].astype(np.int16),
            "arrears_balance": np.round(state["arrears"][selected], 2),
            "payments_past_due": state["arrears_bucket"][selected],
            "arrears_days": (np.minimum(state["arrears_bucket"][selected], 6) * 30).astype(
                np.int16
            ),
            "account_status": status_output[selected],
            "forbearance_flag": forbearance[selected],
            "payment_holiday_flag": payment_holiday[selected],
            "restructure_flag": restructure[selected],
            "redemption_flag": redemption[selected],
            "redemption_reason": redemption_reason[selected],
            "source_system": np.full(selected.size, "SYNTHETIC_MORTGAGE_CORE"),
            "ingestion_timestamp": np.full(selected.size, ingestion),
            "record_version": np.ones(selected.size, dtype=np.int16),
        }
    )
    state["simulation_month_index"][0] = idx + 1
    return frame


def event_frames(state: dict[str, np.ndarray]) -> tuple[pl.DataFrame, pl.DataFrame]:
    count = state["event_loan_index"].size
    event_ids = np.array([f"DEF{i:08d}" for i in range(1, count + 1)])
    defaults = pl.DataFrame(
        {
            "default_event_id": event_ids,
            "loan_id": state["loan_id"][state["event_loan_index"]],
            "default_date": state["event_default_date"],
            "default_reason": state["event_reason"],
            "balance_at_default": np.round(state["event_balance"], 2),
            "ead_at_default": np.round(state["event_ead"], 2),
            "property_value_at_default": np.round(state["event_property_value"], 2),
            "ltv_at_default": state["event_ltv"],
            "default_status": state["event_status"],
            "cure_date": state["event_cure_date"],
            "possession_date": state["event_possession_date"],
            "closure_date": state["event_closure_date"],
            "write_off_amount": np.round(state["event_write_off"], 2),
        }
    )
    rec_events = state["recovery_event_index"]
    months_since = (
        (
            state["recovery_date"].astype("datetime64[M]")
            - state["event_default_date"][rec_events].astype("datetime64[M]")
        )
        .astype(int)
        .astype(np.int16)
    )
    recoveries = pl.DataFrame(
        {
            "recovery_cashflow_id": np.array([f"RCF{i:09d}" for i in state["recovery_sequence"]]),
            "default_event_id": event_ids[rec_events]
            if rec_events.size
            else np.array([], dtype=str),
            "cashflow_date": state["recovery_date"],
            "cashflow_type": state["recovery_type"],
            "cashflow_amount": state["recovery_amount"],
            "months_since_default": months_since,
        }
    )
    return defaults, recoveries
