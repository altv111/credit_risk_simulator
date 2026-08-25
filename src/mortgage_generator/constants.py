"""Shared categorical domains and region factors."""

from __future__ import annotations

import numpy as np

REGIONS = np.array(
    [
        "London",
        "South East",
        "South West",
        "East of England",
        "West Midlands",
        "East Midlands",
        "North West",
        "North East",
        "Yorkshire and The Humber",
        "Wales",
        "Scotland",
        "Northern Ireland",
    ]
)
REGION_WEIGHTS = np.array([0.15, 0.15, 0.09, 0.10, 0.08, 0.07, 0.11, 0.04, 0.08, 0.05, 0.06, 0.02])
REGION_PRICE_FACTOR = np.array(
    [2.05, 1.35, 1.18, 1.20, 0.88, 0.84, 0.82, 0.70, 0.78, 0.75, 0.80, 0.68]
)
