"""Deterministic random helpers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def rng_for(seed: int, stream: int) -> np.random.Generator:
    """Create an independent deterministic PCG64 stream."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))


def logistic(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    clipped = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def stable_ids(prefix: str, count: int) -> npt.NDArray[np.str_]:
    width = max(6, len(str(count)))
    return np.array([f"{prefix}{number:0{width}d}" for number in range(1, count + 1)])
