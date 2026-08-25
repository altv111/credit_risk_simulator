"""Validated generator configuration and YAML loading."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PortfolioConfig(BaseModel):
    """Complete, immutable simulation configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_name: str = "synthetic_uk_mortgages"
    seed: int = Field(default=20260101, ge=0)
    mortgage_count: int = Field(default=1_000, ge=10, le=1_000_000)
    simulation_start: date = date(2025, 1, 31)
    months: int = Field(default=12, ge=1, le=360)
    origination_window_months: int = Field(default=6, ge=0, le=120)
    joint_borrower_probability: float = Field(default=0.38, ge=0, le=1)
    interest_only_probability: float = Field(default=0.12, ge=0, le=1)
    buy_to_let_probability: float = Field(default=0.13, ge=0, le=1)
    annual_redemption_rate: float = Field(default=0.055, ge=0, le=0.5)
    arrears_hazard_multiplier: float = Field(default=1.0, gt=0, le=20)
    cure_hazard_multiplier: float = Field(default=1.35, gt=0, le=10)
    target_rows_per_file: int = Field(default=500_000, ge=10_000, le=5_000_000)
    scenario_id: str = "OBSERVED_SYNTHETIC"

    @model_validator(mode="after")
    def validate_window(self) -> PortfolioConfig:
        if self.origination_window_months > self.months:
            raise ValueError("origination_window_months cannot exceed simulation months")
        return self

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    @property
    def configuration_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


def load_config(path: Path) -> PortfolioConfig:
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    return PortfolioConfig.model_validate(raw)


def save_config(config: PortfolioConfig, path: Path) -> None:
    path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
