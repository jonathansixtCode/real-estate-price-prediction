# Module 5: Fold-Safe Regression Modeling, Cross-Validation & Residual Analysis

## 1. Evaluation Protocol
The 5-fold shuffled cross-validation (`random_state=42`) in `src/modeling.py` and `notebooks/5_Modeling_Evaluation.ipynb` starts from the raw augmented Module 1 training data (`train_augmented.csv`, `n = 1,460`). Within every fold, data cleaning (`_clean_fold()`) and all learned feature engineering steps (`LeakageSafeFeaturePreprocessor`) are fitted strictly on that fold's training rows only:
* Outlier removal (`Id 524`, `Id 1299`), imputation medians/modes, winsorization caps, leave-one-out neighborhood price encoding, explicit ordinal encoding, nominal One-Hot encoding (excluding `renovation_contractor` & `renovation_permit_id`), `log1p` skew transforms, `RobustScaler`, correlation/VIF pruning, and Top-60 selection.
* Validation rows are transformed using training-only parameters and are never filtered by target.
* All **6 required regression architectures** (including `XGBoost 3.2.0` and `LightGBM 4.7.0`) were executed cleanly in `real-estate-env`.

*(Reported CV metrics are means ± SD across the 5 validation folds. The separate `1,459`-row test set has no labels and is used only to export `submissions/module5_predictions.csv`.)*

---

## 2. Six-Model 5-Fold Cross-Validation Benchmark

| Rank | Model | RMSE log (mean ± SD) | R² log | RMSE USD | MAE USD (mean ± SD) | MAPE (mean ± SD) | R² USD |
| ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **XGBoost Regressor** | **0.1386 ± 0.0150** | **0.8760** | **$27,949.23** | **$17,052.10 ± $1,306.16** | **9.86% ± 0.81%** | **0.8651** |
| 2 | Ridge Regression (`alpha=10`) | 0.1397 ± 0.0198 | 0.8723 | $29,926.03 | $17,422.12 ± $1,616.03 | 10.07% ± 0.93% | 0.8320 |
| 3 | Lasso Regression (`alpha=0.001`) | 0.1401 ± 0.0199 | 0.8717 | $30,318.34 | $17,487.17 ± $1,557.96 | 10.10% ± 0.94% | 0.8280 |
| 4 | Linear Regression | 0.1405 ± 0.0205 | 0.8703 | $30,075.23 | $17,578.54 ± $1,681.67 | 10.17% ± 1.00% | 0.8282 |
| 5 | LightGBM Regressor | 0.1421 ± 0.0141 | 0.8695 | $28,856.94 | $17,588.90 ± $1,109.29 | 10.20% ± 0.75% | 0.8570 |
| 6 | Random Forest | 0.1512 ± 0.0147 | 0.8530 | $31,784.01 | $18,681.03 ± $1,425.60 | 10.57% ± 0.86% | 0.8280 |

* **Impact of Module 1–4 fixes:** Ridge improved from `0.1460` → `0.1397` RMSE log, and **XGBoost Regressor** now leads across every single metric (`RMSE_log = 0.1386`, `MAPE = 9.86%`, `R²_USD = 0.8651`).

---

## 3. Module 1 KPI Target Verification (`XGBoost Regressor`)

| KPI Metric | Module 1 Target | Achieved (5-Fold CV Mean) | Status |
| :--- | :---: | :---: | :---: |
| **MAPE (%)** | ≤ 12.0% | **9.86%** | PASS |
| **RMSE (log scale)** | ≤ 0.1500 | **0.1386** | PASS |
| **MAE (USD)** | ≤ $20,000 | **$17,052.10** | PASS |
| **RMSE (USD)** | ≤ $35,000 | **$27,949.23** | PASS |
| **R² (log scale)** | ≥ 0.8500 | **0.8760** | PASS |

All five Module 1 acceptance thresholds are satisfied on fold-safe out-of-fold validation.

---

## 4. Out-of-Fold Residual Diagnostics (`XGBoost Regressor`)

* **Central tendency & spread (log scale):** Mean residual **`-0.0011`**, sample SD (`ddof=1`) **`0.1393`**.
* **Dollar residuals (`actual - predicted`):** Mean **`+$1,342.86`**, Median **`+$1,190.18`**.
* **Normality & tail behavior:** Left-skewed (`-1.5982`), leptokurtic (excess kurtosis `10.2864`); Shapiro-Wilk **`W = 0.8959`**, `p = 2.45e-30`; **`23`** residuals exceed `±3 SD`. (Primarily driven by extreme partial-sale/atypical listings; retaining `Id 524` and `Id 1299` honestly in validation.)
* **Homoscedasticity (Breusch-Pagan test on log residuals):** **`LM = 0.1952`**, **`p = 0.6586`** — no statistically significant heteroscedasticity on the `log1p` scale.
* **Informational context (excluding `Id 524` & `Id 1299` only, not used for CV ranking):** Pooled OOF `RMSE_log = 0.1327`, `MAPE = 9.58%`.

### Systematic Bias by Price Quartile (`actual - predicted`)
| Price Segment | Mean Dollar Residual | Interpretation |
| :--- | ---: | :--- |
| `Q1: Budget (<$130k)` | `-$5,484.74` | Mild average over-prediction |
| `Q2: Mid-Low` | `-$428.71` | Nearly unbiased |
| `Q3: Mid-High` | `-$1,547.13` | Nearly unbiased |
| `Q4: Luxury (>$214k)` | `+$12,944.99` | Systematic under-prediction (typical regression-to-the-mean in upper tail) |

### Top-5 Largest Neighborhood Mean Biases (`n >= 10`, `actual - predicted`)
| Neighborhood | Mean Dollar Residual | Interpretation |
| :--- | ---: | :--- |
| `StoneBr` | `+$25,561.93` | Luxury enclave under-predicted on average |
| `ClearCr` | `+$17,019.24` | Under-predicted on average |
| `Crawfor` | `+$14,538.24` | Historic premium homes under-predicted |
| `NoRidge` | `+$14,473.15` | Luxury enclave under-predicted |
| `Veenker` | `+$12,013.38` | Under-predicted on average |

---

## 5. Saved Artifacts
* `reports/module5_cv_benchmark.csv`
* `reports/module5_residual_diagnostics.json`
* `reports/figures/module5_model_comparison.png`
* `reports/figures/module5_residual_diagnostics.png`
* `submissions/module5_predictions.csv` (`1,459` rows, `0` missing values)
