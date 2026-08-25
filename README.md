# Synthetic UK Mortgage Risk Lab

This project generates a coherent synthetic UK residential mortgage portfolio for data-engineering and mortgage-risk labs. It creates related customers, borrower snapshots, properties, contracts, regional macroeconomic observations, indexed valuations, monthly servicing facts, default episodes, and post-default cash flows.

The data is entirely synthetic and educational. It is not Barclays data, is not calibrated to any lender or UK industry portfolio, and must not be used for pricing, underwriting, capital, accounting, regulatory reporting, or customer decisions.

## Data model

```mermaid
erDiagram
    CUSTOMER ||--o{ LOAN_BORROWER : participates
    MORTGAGE ||--|{ LOAN_BORROWER : has
    PROPERTY ||--|| MORTGAGE : secures
    PROPERTY ||--o{ PROPERTY_VALUATION : valued_by
    MORTGAGE ||--o{ MONTHLY_PERFORMANCE : serviced_as
    MORTGAGE ||--o{ DEFAULT_EVENT : experiences
    DEFAULT_EVENT ||--o{ RECOVERY_CASHFLOW : produces
    MACRO_OBSERVATION }o--o{ MONTHLY_PERFORMANCE : influences
```

| Table | Grain |
|---|---|
| `customer` | One person; no names or exact addresses |
| `loan_borrower` | One borrower attached to one loan |
| `property` | One security property |
| `mortgage` | One mortgage contract |
| `macro_observation` | One reporting month and region |
| `property_valuation` | One property valuation event |
| `monthly_performance` | One active loan at one month end |
| `default_event` | One default episode; repeat episodes are possible |
| `recovery_cashflow` | One post-default recovery or workout cost |

Raw source facts intentionally exclude derived IRB measures such as PD, downturn LGD, CCF, risk weights, and regulatory expected loss. Those belong in future governed transformation/model layers, not in simulated source records.

## Modelling approach

Each household receives a latent financial-strength factor. It drives correlated income, credit score, existing debt, commitments, affordability, missed-payment probability, and cure probability. Joint borrowers share household strength while retaining individual variation. Property values are built from regional, property-type, and bedroom factors plus controlled log-normal variation. Mortgage balances are valuation multiplied by a selected LTV band, rounded to the nearest £100; therefore `original_loan_amount / original_valuation` exactly defines the recorded LTV. Deposits use purchase price less balance, floored at zero for remortgage-like high-LTV cases.

The macro path is deterministic and stylised: initial stability, rising base and mortgage rates, mild HPI decline, higher unemployment and inflation, then partial recovery. Regional HPI indexes update property values. Tracker/variable loans and fixed loans after their fixed period reset against base rate plus a contract margin.

The monthly engine holds only current NumPy state plus the current Polars frame. Repayment loans use standard annuity amortisation; interest-only contracts normally retain principal. A documented logistic score uses strength, credit, current LTV, payment burden, unemployment, rate shock and prior arrears. States include `PERFORMING`, three arrears stages, `DEFAULT`, `CURED`, `REDEEMED`, `POSSESSION`, `WRITTEN_OFF`, and `CLOSED`. Terminal loans never reactivate. Defaults can cure or move through possession and collateral sale. Recovery amounts are positive; legal, maintenance, and sale costs are negative. This is a testing hazard model, not a validated credit-risk model.

## Install and run

Python 3.12 or later is required.

```bash
python -m venv .venv
.venv/Scripts/activate
python -m pip install -e ".[dev]"

mortgage-generator generate --config configs/portfolio_dev.yaml --output output/dev
mortgage-generator validate --dataset output/dev
mortgage-generator inspect --dataset output/dev
```

Existing output is never silently replaced. Add `--overwrite` only when you deliberately want to replace that exact dataset directory.

Preset configurations cover 1,000 loans/12 months, 10,000 loans/60 months, and 100,000 loans/60 months:

```bash
mortgage-generator generate --config configs/portfolio_10k.yaml --output output/intermediate
mortgage-generator generate --config configs/portfolio_100k.yaml --output output/full
```

The full preset ordinarily yields roughly five to six million monthly rows because originations are staggered and redeemed/closed accounts leave the active population. It writes one monthly partition at a time; memory is approximately proportional to loan count, not total history. `target_rows_per_file` controls file sizing.

## Configuration

YAML options include the seed, mortgage count, simulation start month, history length, origination window, joint/interest-only/buy-to-let proportions, annual redemption rate, development event multipliers, target Parquet file size, and macro scenario identifier. Pydantic rejects unknown or invalid options. A configuration plus seed reproduces logical table contents. Manifest generation timestamps and Parquet implementation metadata may differ at byte level; deterministic logical Arrow checksums are recorded.

## Output and continued monthly feeds

Historical facts use explicit PyArrow schemas and Zstandard Parquet under `historical_backfill/`. Monthly performance is partitioned by reporting year/month; valuations are partitioned by year. Audit manifests, JSON/text validation reports, current state, and an `inbound/` landing area live beside the backfill.

After a backfill, advance exactly the next month:

```bash
mortgage-generator generate-month \
  --state-path output/dev/state/latest \
  --month 2026-01 \
  --format csv
```

The month must match the saved state's next deterministic month. The command emits `inbound/monthly_performance_YYYY_MM.csv` and advances logical state after successful writing. Historical CSV is deliberately unsupported.

## Quality controls

Generation fails if critical validation fails. Checks cover borrower/property references, date order, LTV arithmetic, positive values, unique monthly grain, pre-origination records, balance continuity, payment splits, terminal-state reactivation, default linkage, cure/possession/closure ordering, recovery timing, and valid rate domains. Monetary reconciliation tolerance is £0.03 because source facts are rounded to pennies.

Run engineering checks with:

```bash
pytest
ruff check .
ruff format --check .
mypy src/mortgage_generator
```

## Simplifications and limitations

- Geography and postcode sectors are synthetic categories, not real addresses.
- Macro paths and hazards are deliberately stylised and elevated in development mode so rare-event pipelines receive examples.
- Affordability does not model tax, detailed household expenditure, fees, offsets, overpayments, or daily interest.
- Valuation confidence and sale haircuts are simple assumptions; legal timelines are compressed.
- Only one property per mortgage and one mortgage per property are supported in version one.
- Incremental mode emits monthly performance CSV; evolving event-table deltas remain in saved state until a future event-feed feature is added.
- Monetary fields use float64 with penny rounding for lab convenience rather than production decimal ledger arithmetic.
