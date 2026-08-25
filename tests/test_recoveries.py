from __future__ import annotations

import numpy as np

from mortgage_generator.recoveries import append_cashflows


def test_recovery_signs_and_append() -> None:
    state = {
        "recovery_event_index": np.array([], dtype=np.int64),
        "recovery_date": np.array([], dtype="datetime64[D]"),
        "recovery_type": np.array([], dtype="U30"),
        "recovery_amount": np.array([], dtype=float),
        "recovery_sequence": np.array([], dtype=np.int64),
    }
    append_cashflows(
        state, np.array([0]), np.datetime64("2025-04-30"), "COLLATERAL_SALE", np.array([100_000.0])
    )
    append_cashflows(
        state, np.array([0]), np.datetime64("2025-04-30"), "LEGAL_COST", np.array([-2_000.0])
    )
    assert state["recovery_amount"].tolist() == [100_000.0, -2_000.0]
    assert state["recovery_sequence"].tolist() == [1, 2]
