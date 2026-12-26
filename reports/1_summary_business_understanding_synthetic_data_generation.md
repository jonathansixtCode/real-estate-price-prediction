# Module 1: Business Understanding & Synthetic Contextual Data Generation
**Project:** House Price Prediction for a Real Estate Listing Platform (Ames, Iowa)

---

## 1. Executive Summary & Objectives
The goal of Module 1 is to establish the business framing for an automated real estate valuation model in Ames, Iowa, define measurable KPI targets and asymmetric error costs, and enrich the foundational Kaggle Ames Housing dataset with realistic, deterministic contextual data (`seed=42` for train, `seed=43` for test).

### Core Objectives:
1. **Business Framing & KPIs:** Define the core property valuation problem, quantify asymmetric error costs (overvaluation vs. undervaluation risks for buyers, sellers, and platform trust), and establish concrete KPI acceptance thresholds.
2. **Base Data Ingestion:** Load the raw Kaggle `train.csv` ($1,460$ rows) and `test.csv` ($1,459$ rows) datasets.
3. **Synthetic Feature Augmentation:** Generate **13 deterministic synthetic contextual features** spanning neighborhood amenities, renovation history, market liquidity, and macroeconomic conditions using `numpy` and `Faker`.
4. **Data Validation & Sanity Checks:** Verify data completeness, statistical distributions, logical ranges, `has_renovation` consistency, and real-world business realism across both datasets.

---

## 2. Business Problem, Asymmetric Error Costs & KPI Targets

### Core Business Question
> *"Given a property's structural characteristics, neighborhood context, and macroeconomic conditions, what is its estimated fair market price, and how confident is that estimate?"*

### Asymmetric Error Cost Framing
Valuation errors carry unequal commercial and reputational consequences for a listing platform:

| Error Direction | Example Scenario | Operational & Business Cost Impact | Estimated Cost / Risk Weight |
| :--- | :--- | :--- | :--- |
| **Over-valuation** (`Predicted > Actual`) | Listing priced 10–15%+ above fair market value | Scares away qualified buyers, reduces inquiry velocity, increases Days on Market (DOM), forces eventual price cuts ("stale listing stigma"), and erodes platform trust with buyers and lenders. | **Higher risk (~1.2–1.5x)** per unit of percentage error beyond ±10%, especially in Budget/Mid-tier segments where buyers are financing-constrained. |
| **Under-valuation** (`Predicted < Actual`) | Listing priced 10–15%+ below fair market value | Leaves seller equity on the table (direct opportunity cost on a $180k home: **$18k at -10%**), lowers brokerage commission revenue (at ~3% commission: **-$540 per -10% underpricing**), and drives seller churn to competing platforms. | **Baseline risk (1.0x)**, plus high churn/reputation sensitivity for Luxury properties (>$250k). |

### Concrete Valuation KPIs & Error Tolerance Targets
*(Thresholds defined upfront as platform readiness criteria prior to model benchmarking in Module 5):*

| KPI Metric | Target Threshold | Acceptable Band / Escalation Rule | Business Rationale |
| :--- | :---: | :---: | :--- |
| **MAPE** (Mean Absolute Percentage Error) | **≤ 12.0%** | Warning: 12%–15%; Fail/Retrain: > 15% | Platform-wide relative valuation accuracy across Budget to Luxury tiers. |
| **RMSE (log scale)** | **≤ 0.15** | Stretch goal: ≤ 0.12 | Primary CV selection metric penalizing large multiplicative errors proportionally. |
| **MAE (USD)** | **≤ $20,000** | Warning: $20k–$25k | Typical absolute dollar deviation on a median-priced Ames home (~$163k). |
| **RMSE (USD)** | **≤ $35,000** | Escalate high-value outliers (> 20% error) | Controls severe mispricings that damage seller/buyer trust. |
| **R² (log scale)** | **≥ 0.85** | Baseline floor: ≥ 0.80 | Proportion of log-price variance explained by the model. |
| **Point-Error Tolerance Band** | **±10% (standard)** | > 20% error triggers mandatory human appraisal review | Supports instant automated estimates with tiered confidence ranges (80%–99% CI). |
| **Prediction Interval Coverage** | **≈ Nominal (e.g., 88%–92% for 90% CI)** | Recalibrate if under-coverage > 5 pp | Ensures defensible uncertainty quantification for agents and buyers. |

---

## 3. Dataset Overview & Pipeline Execution
Running the deterministic pipeline (`run_module_1(..., seed=42)` in the `real-estate-env` environment with `Faker==40.54.0`) augmented both Kaggle splits cleanly:

| Dataset | Output File | Seed | Rows | Total Columns | Missing Required Synthetic Values | Structural `"None"` / `NaN` Rows (unrenovated) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Training Set** | `train_augmented.csv` | `42` | $1,460$ | $94$ | $0$ | $665$ (`45.55%`) |
| **Test Set** | `test_augmented.csv` | `43` | $1,459$ | $93$ | $0$ | $700$ (`47.98%`) |

*(Note: Unrenovated rows store the literal string `"None"` in `renovation_type`, `renovation_contractor`, and `renovation_permit_id` in-memory/CSV, which Pandas parses as `NaN` on default reload. `validate_synthetic_data()` explicitly verifies zero missing values across all required columns and zero missing/`"None"` entries for renovated homes.)*

---

## 4. Synthetic Contextual Features (13 Features)
Full specifications (units, code clip bounds, schema bounds, missing semantics, and exact formulas) are documented in [`data_dictionary_synthetic_contextual_features.md`](../data_dictionary_synthetic_contextual_features.md).

### A. Location & Neighborhood Amenities
* `distance_to_school_km`: Proximity to the nearest school (km), conditioned on `NEIGHBORHOOD_BASELINES`.
* `distance_to_hospital_km`: Proximity to the nearest hospital/medical facility (km).
* `distance_to_transit_km`: Proximity to the nearest public transit stop (km).
* `amenity_composite_score`: Weighted linear accessibility index (`100 - (8*school + 4.5*hospital + 25*transit)`), clipped to `[25.0, 98.0]`.

### B. Property Renovation History
* `has_renovation`: Binary flag (`1` if formal remodel `YearBuilt < YearRemodAdd <= YrSold`, else `25%` Bernoulli draw when property age `> 20` years).
* `renovation_type`: Categorical scope (`"None"`, `Cosmetic`, `Kitchen_Bath`, `Major_Structural`) conditioned on `OverallQual` and formal remodel status.
* `renovation_cost_usd`: Estimated capital expenditure in USD (`$0.00` if unrenovated; lognormal cost scaled by remodel type and `GrLivArea`, clipped to `[2,500, 125,000]`).
* `renovation_contractor`: Company name drawn from 25 `Faker("en_US")` generated contractors (fallback pool of 5 local names if `Faker` is unavailable); excluded from ML modeling.
* `renovation_permit_id`: Municipal permit identifier (`PRM-YYYY-XXXXX`, 795 unique in train); excluded from ML modeling.

### C. Market Liquidity & Macroeconomic Indicators
* `days_on_market`: Listing duration prior to sale (days), modeled from `OverallQual`, `OverallCond`, and `MoSold` seasonality with lognormal noise.
* `mortgage_rate_pct`: 30-year fixed mortgage rate (%) derived from `MACRO_BY_YEAR` (`2006–2010`) + seasonal sine term + noise.
* `local_price_index`: Regional Ames housing price index (`2006` annual base = `102.5`) tracking pre-2008 expansion, downturn, and stabilization.
* `unemployment_rate_pct`: Local Story County unemployment rate (%) tied to `YrSold` + noise.

---

## 5. Summary Statistics & Validation Results

### Key Validation Metrics
* **Training Set (`train_augmented.csv`):**
  * **Renovation Rate:** `54.45%` (`795` renovated, `665` unrenovated)
  * **Average Days on Market (DOM):** `40.50` days
  * **Average Amenity Composite Score:** `69.19`
  * **Correlation `corr(amenity_composite_score, SalePrice)`:** **`+0.146`** (positive sanity check passed)
* **Test Set (`test_augmented.csv`):**
  * **Renovation Rate:** `52.02%` (`759` renovated, `700` unrenovated)
  * **Average Days on Market (DOM):** `39.93` days
  * **Average Amenity Composite Score:** `69.01`

### Numerical Feature Distribution & SalePrice Correlation (`train_augmented.csv`, $N = 1,460$)

| Feature | Mean | Std. Dev. | Min | 25% (Q1) | Median (50%) | 75% (Q3) | Max | Corr. w/ `SalePrice` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `distance_to_school_km` | `1.08` | `0.27` | `0.43` | `0.89` | `1.06` | `1.23` | `2.41` | `-0.3264` |
| `distance_to_hospital_km` | `2.31` | `0.59` | `0.97` | `1.95` | `2.27` | `2.61` | `5.10` | `-0.0675` |
| `distance_to_transit_km` | `0.47` | `0.16` | `0.08` | `0.38` | `0.46` | `0.55` | `1.24` | `-0.0699` |
| `amenity_composite_score` | `69.19` | `7.92` | `29.73` | `65.70` | `69.81` | `74.50` | `86.16` | `+0.1456` |
| `has_renovation` | `0.54` | `0.50` | `0.00` | `0.00` | `1.00` | `1.00` | `1.00` | `-0.0862`* |
| `renovation_cost_usd` | `$10,764.22` | `$16,633.16` | `$0.00` | `$0.00` | `$6,297.72` | `$13,017.09` | `$125,000.00` | `+0.3688` |
| `days_on_market` | `40.50` | `21.13` | `9.00` | `26.00` | `36.00` | `50.00` | `209.00` | `-0.1355` |
| `mortgage_rate_pct` | `5.78%` | `0.67%` | `4.51%` | `5.04%` | `6.06%` | `6.35%` | `6.56%` | `+0.0293` |
| `local_price_index` | `98.93` | `4.63` | `90.76` | `93.54` | `99.94` | `103.15` | `105.11` | `+0.0273` |
| `unemployment_rate_pct` | `4.66%` | `1.06%` | `3.40%` | `3.77%` | `4.14%` | `5.99%` | `6.44%` | `-0.0245` |

*\*Simpson's Paradox / Age Confounding Check:* `has_renovation` shows a slightly negative raw bivariate correlation (`-0.0862`) because renovated homes are on average **more than twice as old** at sale (`48.54` vs. `22.21` years) and have slightly lower mean `OverallQual` (`5.90` vs. `6.34`). Among renovated properties, `renovation_cost_usd` correlates positively with `SalePrice` (`+0.3688`).

---

## 6. Visual Realism Verification
Visual inspection via distribution plots and boxplots in `notebooks/1_data_generation.ipynb` confirms realistic domain behavior:
1. **Amenity Composite Score:** Unimodal, left-skewed distribution (`29.73` to `86.16`, mean `69.19`) with no artificial edge-clipping pileup. High-access central and premier neighborhoods (`OldTown`: `79.84`, `BrkSide`: `76.69`, `SWISU`: `76.37`, `Somerst`: `76.32`, `NridgHt`: `76.01`) score above outer neighborhoods (`Mitchel`: `51.36`, `MeadowV`: `33.50`), and all three distances correlate negatively with `SalePrice`.
2. **Renovation Cost (Renovated Homes):** Right-skewed cost distribution across the `795` renovated properties (`min: $3,897.81`, `median: $11,749.85`, `mean: $19,768.25`, `max: $125,000.00`), separating frequent cosmetic updates from major kitchen/bath and structural remodels.
3. **Days on Market (DOM):** Right-skewed liquidity distribution centered around a median of `36` days (`IQR: 26–50` days) with realistic slow-moving outlier listings extending up to `209` days and expected negative correlation with `SalePrice` (`-0.1355`).
4. **30-Year Mortgage Rate by Sale Year (`YrSold`):** Reflects temporal macroeconomic shifts across `2006–2010`, stepping down from `~6.4%` (`2006`) to `~4.7%` (`2010`).
