"""Stable Arrow schemas for every source table."""

from __future__ import annotations

import pyarrow as pa

DATE = pa.date32()
MONEY = pa.float64()
RATE = pa.float64()
TS = pa.timestamp("us", tz="UTC")

SCHEMAS: dict[str, pa.Schema] = {
    "customer": pa.schema(
        [
            ("customer_id", pa.string()),
            ("birth_year", pa.int16()),
            ("region", pa.string()),
            ("postcode_sector", pa.string()),
            ("employment_status", pa.string()),
            ("customer_since_date", DATE),
            ("existing_customer_flag", pa.bool_()),
        ]
    ),
    "loan_borrower": pa.schema(
        [
            ("loan_id", pa.string()),
            ("customer_id", pa.string()),
            ("borrower_role", pa.string()),
            ("income_at_origination", MONEY),
            ("employment_status_at_origination", pa.string()),
            ("credit_score_at_origination", pa.int16()),
            ("existing_debt_at_origination", MONEY),
            ("monthly_commitments_at_origination", MONEY),
        ]
    ),
    "property": pa.schema(
        [
            ("property_id", pa.string()),
            ("property_type", pa.string()),
            ("region", pa.string()),
            ("postcode_sector", pa.string()),
            ("construction_year_band", pa.string()),
            ("bedroom_count", pa.int8()),
            ("tenure", pa.string()),
            ("new_build_flag", pa.bool_()),
            ("original_purchase_price", MONEY),
            ("original_valuation", MONEY),
        ]
    ),
    "mortgage": pa.schema(
        [
            ("loan_id", pa.string()),
            ("property_id", pa.string()),
            ("application_date", DATE),
            ("origination_date", DATE),
            ("maturity_date", DATE),
            ("original_loan_amount", MONEY),
            ("deposit_amount", MONEY),
            ("mortgage_purpose", pa.string()),
            ("occupancy_type", pa.string()),
            ("repayment_type", pa.string()),
            ("interest_rate_type", pa.string()),
            ("product_type", pa.string()),
            ("original_term_months", pa.int16()),
            ("initial_interest_rate", RATE),
            ("fixed_rate_end_date", DATE),
            ("original_ltv", RATE),
            ("income_multiple", pa.float64()),
            ("account_status", pa.string()),
        ]
    ),
    "macro_observation": pa.schema(
        [
            ("reporting_date", DATE),
            ("region", pa.string()),
            ("scenario_id", pa.string()),
            ("unemployment_rate", RATE),
            ("house_price_index", pa.float64()),
            ("base_rate", RATE),
            ("mortgage_rate_index", RATE),
            ("inflation_rate", RATE),
            ("income_growth_rate", RATE),
        ]
    ),
    "property_valuation": pa.schema(
        [
            ("property_id", pa.string()),
            ("valuation_date", DATE),
            ("valuation_amount", MONEY),
            ("valuation_type", pa.string()),
            ("hpi_index_used", pa.float64()),
            ("valuation_confidence", pa.float64()),
        ]
    ),
    "monthly_performance": pa.schema(
        [
            ("loan_id", pa.string()),
            ("reporting_date", DATE),
            ("opening_balance", MONEY),
            ("closing_balance", MONEY),
            ("scheduled_payment", MONEY),
            ("actual_payment", MONEY),
            ("principal_paid", MONEY),
            ("interest_paid", MONEY),
            ("current_interest_rate", RATE),
            ("remaining_term_months", pa.int16()),
            ("arrears_balance", MONEY),
            ("payments_past_due", pa.int8()),
            ("arrears_days", pa.int16()),
            ("account_status", pa.string()),
            ("forbearance_flag", pa.bool_()),
            ("payment_holiday_flag", pa.bool_()),
            ("restructure_flag", pa.bool_()),
            ("redemption_flag", pa.bool_()),
            ("redemption_reason", pa.string()),
            ("source_system", pa.string()),
            ("ingestion_timestamp", TS),
            ("record_version", pa.int16()),
        ]
    ),
    "default_event": pa.schema(
        [
            ("default_event_id", pa.string()),
            ("loan_id", pa.string()),
            ("default_date", DATE),
            ("default_reason", pa.string()),
            ("balance_at_default", MONEY),
            ("ead_at_default", MONEY),
            ("property_value_at_default", MONEY),
            ("ltv_at_default", RATE),
            ("default_status", pa.string()),
            ("cure_date", DATE),
            ("possession_date", DATE),
            ("closure_date", DATE),
            ("write_off_amount", MONEY),
        ]
    ),
    "recovery_cashflow": pa.schema(
        [
            ("recovery_cashflow_id", pa.string()),
            ("default_event_id", pa.string()),
            ("cashflow_date", DATE),
            ("cashflow_type", pa.string()),
            ("cashflow_amount", MONEY),
            ("months_since_default", pa.int16()),
        ]
    ),
}
