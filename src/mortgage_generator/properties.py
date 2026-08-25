"""Property generation driven by region, type, bedrooms, and controlled noise."""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import PortfolioConfig
from .constants import REGION_PRICE_FACTOR, REGIONS
from .random import rng_for, stable_ids


def generate_properties(config: PortfolioConfig) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    rng = rng_for(config.seed, 10)
    n = config.mortgage_count
    region_idx = rng.choice(
        len(REGIONS),
        n,
        p=np.array([0.15, 0.15, 0.09, 0.10, 0.08, 0.07, 0.11, 0.04, 0.08, 0.05, 0.06, 0.02]),
    )
    regions = REGIONS[region_idx]
    property_type = rng.choice(
        np.array(["DETACHED", "SEMI_DETACHED", "TERRACED", "FLAT"]),
        n,
        p=np.array([0.23, 0.30, 0.25, 0.22]),
    )
    bedrooms = np.clip(
        np.rint(
            rng.normal(2.8, 0.85, n)
            + (property_type == "DETACHED") * 0.8
            - (property_type == "FLAT") * 0.8
        ),
        1,
        6,
    ).astype(np.int8)
    type_factor = np.select(
        [
            property_type == "DETACHED",
            property_type == "SEMI_DETACHED",
            property_type == "TERRACED",
        ],
        [1.38, 1.08, 0.92],
        default=0.78,
    )
    values = 155_000 * REGION_PRICE_FACTOR[region_idx] * type_factor * (1 + 0.19 * (bedrooms - 2))
    values *= np.exp(rng.normal(0, 0.20, n))
    valuation = np.round(np.clip(values, 55_000, 2_500_000) / 100) * 100
    purchase_price = (
        np.round(valuation * np.clip(rng.normal(0.99, 0.035, n), 0.96, 1.10) / 100) * 100
    )
    new_build = rng.random(n) < 0.12
    construction_band = rng.choice(
        np.array(["PRE_1919", "1919_1944", "1945_1964", "1965_1980", "1981_2000", "POST_2000"]),
        n,
        p=np.array([0.13, 0.10, 0.16, 0.20, 0.20, 0.21]),
    )
    construction_band = np.where(new_build, "POST_2000", construction_band)
    property_ids = stable_ids("PRP", n)
    postcode = np.array([f"SYN-{idx:02d}-{i % 25:02d}" for i, idx in enumerate(region_idx)])
    frame = pl.DataFrame(
        {
            "property_id": property_ids,
            "property_type": property_type,
            "region": regions,
            "postcode_sector": postcode,
            "construction_year_band": construction_band,
            "bedroom_count": bedrooms,
            "tenure": np.where(
                property_type == "FLAT",
                rng.choice(["LEASEHOLD", "FREEHOLD"], n, p=[0.86, 0.14]),
                "FREEHOLD",
            ),
            "new_build_flag": new_build,
            "original_purchase_price": purchase_price,
            "original_valuation": valuation,
        }
    )
    return frame, {
        "property_id": property_ids,
        "region": regions,
        "region_idx": region_idx,
        "original_valuation": valuation,
        "purchase_price": purchase_price,
    }
