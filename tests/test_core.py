from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from pydantic import ValidationError

from mortgage_generator.calculations import indexed_property_value, scheduled_payment
from mortgage_generator.config import PortfolioConfig
from mortgage_generator.defaults import (
    cure_probability,
    default_probability,
    missed_payment_probability,
)
from mortgage_generator.random import rng_for


def test_configuration_validation() -> None:
    with pytest.raises(ValidationError):
        PortfolioConfig(mortgage_count=5)
    with pytest.raises(ValidationError):
        PortfolioConfig(months=6, origination_window_months=7)
    assert (
        PortfolioConfig(simulation_start=date(2025, 1, 31)).configuration_hash
        == PortfolioConfig().configuration_hash
    )


def test_random_stream_is_deterministic_and_separated() -> None:
    assert np.array_equal(rng_for(7, 2).random(20), rng_for(7, 2).random(20))
    assert not np.array_equal(rng_for(7, 2).random(20), rng_for(7, 3).random(20))


def test_repayment_and_interest_only_payments() -> None:
    balance = np.array([200_000.0, 200_000.0])
    rates = np.array([0.06, 0.06])
    result = scheduled_payment(
        balance, rates, np.array([360, 360], dtype=np.int32), np.array([False, True])
    )
    assert result[0] == pytest.approx(1199.10, abs=0.02)
    assert result[1] == pytest.approx(1000.0)


def test_property_value_indexing() -> None:
    result = indexed_property_value(np.array([250_000.0]), np.array([108.0]), np.array([100.0]))
    assert result.item() == pytest.approx(270_000.0)


def test_transition_hazards_have_expected_direction() -> None:
    strong_to_weak = np.array([1.5, -1.5])
    miss = missed_payment_probability(
        strong_to_weak,
        np.array([780.0, 520.0]),
        np.array([0.55, 1.05]),
        np.array([0.15, 0.42]),
        np.array([0.04, 0.08]),
        np.array([0.0, 0.04]),
        np.array([0.0, 3.0]),
        1.0,
    )
    assert miss[1] > miss[0]
    cures = cure_probability(strong_to_weak, np.array([1.0, 3.0]), 1.0)
    assert cures[0] > cures[1]
    defaults = default_probability(strong_to_weak, np.array([0.6, 1.1]), np.array([3.0, 5.0]))
    assert defaults[1] > defaults[0]
