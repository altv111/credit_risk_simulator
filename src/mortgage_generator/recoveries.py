"""Recovery cash-flow append operations and sign convention."""

from __future__ import annotations

import numpy as np

RECOVERY_TYPES = np.array(
    [
        "CUSTOMER_REPAYMENT",
        "COLLATERAL_SALE",
        "INSURANCE_RECOVERY",
        "LEGAL_COST",
        "PROPERTY_MAINTENANCE_COST",
        "PROPERTY_SALE_COST",
    ]
)


def append_cashflows(
    state: dict[str, np.ndarray],
    event_indices: np.ndarray,
    cashflow_date: np.datetime64,
    cashflow_type: str,
    amount: np.ndarray,
) -> None:
    """Append positive recoveries or negative workout costs after default."""
    if event_indices.size == 0:
        return
    count_before = state["recovery_event_index"].size
    state["recovery_event_index"] = np.concatenate(
        (state["recovery_event_index"], event_indices.astype(np.int64))
    )
    state["recovery_date"] = np.concatenate(
        (state["recovery_date"], np.full(event_indices.size, cashflow_date, dtype="datetime64[D]"))
    )
    state["recovery_type"] = np.concatenate(
        (state["recovery_type"], np.full(event_indices.size, cashflow_type, dtype="U30"))
    )
    state["recovery_amount"] = np.concatenate((state["recovery_amount"], np.round(amount, 2)))
    state["recovery_sequence"] = np.concatenate(
        (
            state["recovery_sequence"],
            np.arange(count_before + 1, count_before + event_indices.size + 1),
        )
    )
