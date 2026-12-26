# Module 7: Production Model Monitoring, Drift Detection & Automated Retraining

## 1. Overview & Objectives
This module implements a **simulated production monitoring workflow** for the updated fold-safe **`XGBRegressor`** bundle (`models/ames_housing_bundle.joblib`, 60 selected features from Modules 4–6). It detects both **data drift** (covariate shift) and **prediction error degradation** (concept drift) and evaluates automated retraining triggers.

* **Baseline Model:** `XGBRegressor` (60 features, pooled fold-safe OOF `RMSE_log = 0.13922`)
* **Reference Dataset:** `data/processed/X_train_selected.csv` ($n = 1,458$)
* **Stream Source:** `data/processed/X_test_selected.csv` (8 weekly batches × 120 sales = 960 transactions)
* **Monitoring Engine:** `src/monitoring.py` (built-in standalone HTML governance dashboard; `Evidently` is not installed in `real-estate-env`)

---

## 2. Production Stream Simulation & Statistical Safeguards
* **Weeks 1–4 (Stationary Phase):** Listings follow historical feature distributions with mild Gaussian jitter applied **only to truly continuous features (`nunique > 10`)**.
* **Weeks 5–8 (Market Shift / Drift Phase):** Progressive upward shift on key value drivers (`OverallQual`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `GarageArea`, `Neighborhood_Median_PricePerSqM`, `GarageCars`) combined with progressive concept drift (`+0.08 * severity` on `log1p(SalePrice)`).
* **Discrete PSI Fix:** `compute_psi()` now uses discrete level proportions for binary/low-cardinality ordinal features (`nunique <= 10`) instead of continuous quantile/linear binning. This eliminated prior artificial `PSI = 5.4–5.9` spikes on binary dummies (`CentralAir_Y`, `KitchenQual_TA`, etc.) and low-cardinality ordinals (`PavedDrive`, `BsmtCond`).

---

## 3. Data Drift Analysis (Weeks 5–8 vs. Training Reference)
Comparing the shifted production window ($n = 480$) against `X_train_selected.csv` ($n = 1,458$) using **PSI**, **two-sample KS test**, and **Wasserstein distance**:

* **Overall Drift Rate:** **6 out of 60 features (10.0%)** flagged as drifted.
* **Top Drifted Features (cleanly matching the simulated shifts):**

| Rank | Feature | PSI | KS Statistic | p-value | Mean Shift (`z`) | Drift |
| ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | `Neighborhood_Median_PricePerSqM` | `1.68722` | `0.3403` | `0.0000` | `+0.5328` | True (Severe) |
| 2 | `GarageArea` | `0.24729` | `0.2015` | `0.0000` | `+0.3852` | True (Moderate–High) |
| 3 | `TotalBsmtSF` | `0.23984` | `0.2092` | `0.0000` | `+0.4093` | True (Moderate–High) |
| 4 | `1stFlrSF` | `0.22892` | `0.1895` | `0.0000` | `+0.4797` | True (Moderate–High) |
| 5 | `OverallQual` | `0.21571` | `0.2773` | `0.0000` | `+0.4571` | True (Moderate–High) |
| 6 | `TotRmsAbvGrd` | `0.19865` | `0.1742` | `0.0000` | `-0.1073` | True (Moderate) |

---

## 4. Batch & Sliding-Window Rolling Error Tracking
Both weekly batch metrics (`module7_batch_error_metrics.csv`) and sliding-window rolling metrics (`window_size = 180`, `step_size = 60`; `module7_rolling_error_metrics.csv`) are now tracked and exported separately:

* **Baseline CV `RMSE_log`:** `0.13922`
* **Retraining Alert Threshold (`+20%`):** **`0.16706`**
* **Weekly Batch Trajectory (`RMSE_log`):**
  * Stationary Weeks 1–4: `0.12867`, `0.14376`, `0.12136`, `0.14725`
  * Drift Weeks 5–8: `0.14997`, `0.14830`, `0.15263`, **`0.16245`**
* **Sliding-Window Rolling Trajectory (`n = 180`):**
  * `rolling_rmse_log` rises steadily from `0.12543–0.14070` (stationary) to **`0.15911`** at `n = 960` (`rolling_rmse_usd`: `$23,991` → **`$39,467`**; `rolling_mae_usd`: `$17,274` → **`$27,669`**).

---

## 5. Governance & Automated Retraining Triggers (`evaluate_retraining_triggers`)
`evaluate_retraining_triggers()` now evaluates **`rolling_rmse_degradation_exceeded`** using the latest **sliding-window rolling RMSE** (`0.15911`) rather than a single noisy batch:

| Trigger Rule | Observed | Threshold | Status |
| :--- | ---: | ---: | :---: |
| `covariate_drift_share_exceeded` | `10.0%` (`6/60`) | `>= 15.0%` | False |
| `severe_feature_psi_exceeded` | **`1.68722`** | `>= 0.25` | **True** |
| `rolling_rmse_degradation_exceeded` | `0.15911` (`n=180` rolling) | `>= 0.16706` | False |
| `new_labeled_volume_ready` | **`960` sales** | `>= 250` | **True** |

* **Decision:** **`retraining_recommended = True`** (`1` active drift alert: `severe_feature_psi_exceeded`, plus sufficient labeled volume `960 >= 250`).
* **Recommended Action:** Re-run Modules 3–6 on combined historical + recent closed sales and validate a challenger model before promotion.

---

## 6. Generated Artifacts
* `reports/module7_feature_drift_report.csv`
* `reports/module7_batch_error_metrics.csv`
* `reports/module7_rolling_error_metrics.csv` *(now true 180-sale sliding-window metrics)*
* `reports/module7_monitoring_audit.json`
* `reports/module7_monitoring_dashboard.html`
* `reports/figures/module7_data_drift_analysis.png`
* `reports/figures/module7_rolling_error_tracking.png`
