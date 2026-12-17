# Module 7: Production Model Monitoring, Drift Detection & Automated Retraining

## 1. Overview & Objectives

This module demonstrates a **simulated production monitoring** workflow for the local fold-safe Ames Housing bundle (`RandomForestRegressor`, 60 features). The bundle has not been redeployed to the live services. The workflow detects shifts in simulated incoming feature distributions (*Data Drift*) and prediction errors (*Concept Drift*) to evaluate retraining triggers.

* **Baseline Model:** `models/ames_housing_bundle.joblib` (`RandomForestRegressor`, 60 selected features)
* **Reference Dataset:** `X_train_selected.csv` ($n = 1,458$)
* **Reference Metric (pooled fold-safe OOF RMSE, `log1p`):** `0.15730`
* **Monitoring Engine:** `src/monitoring.py` (built-in standalone HTML governance report; `Evidently` is unavailable in this environment)

## 2. Production Stream Simulation

To simulate realistic production behavior over time, **8 weekly batches** of 120 property sales each (totaling **960 transactions**) are generated:

* **Weeks 1–4 (Stationary Phase):** Incoming data distributions closely match the historical training data.
* **Weeks 5–8 (Market Shift / Drift Phase):** A progressive market shift occurs:
  * **Covariate Drift:** Increasing proportion of newer, larger, and higher-end properties.
  * **Concept Drift:** Rising overall price levels alter the underlying relationship between property features and sale prices.

## 3. Data Drift Analysis (Weeks 5–8 vs. Reference)

Comparing the shifted production window ($n = 480$) against the training reference ($n = 1,458$) using statistical metrics (**Population Stability Index [PSI]**, **Kolmogorov-Smirnov [KS] test**, and **Wasserstein Distance**) yields the following results:

* **Overall Drift Rate:** Statistically significant drift detected in **19 out of 60 features (31.7%)**.
* **Top Drifting Features:**
  1. `CentralAir_Y`: PSI = `5.90948` (severe drift)
  2. `KitchenQual_TA`: PSI = `5.84604` (severe drift)
  3. `BsmtExposure_No`: PSI = `5.32129` (severe drift)

## 4. Rolling Prediction Error Tracking & Performance Degradation

Prediction accuracy is monitored both per weekly batch and across a rolling window (`window_size = 180`) using **RMSE** and **MAE** (on both `log1p` and dollar scales):

* **Alert Threshold:** `+20%` degradation relative to the baseline RMSE (`0.15730` $\rightarrow$ **`0.18876`**).
* **Error Trajectory:**
  * Batch `rmse_log` values for weeks 1–8 are `0.16353`, `0.15231`, `0.16334`, `0.15170`, `0.17905`, `0.16347`, `0.15399`, and `0.16447`.
  * The latest batch is **below** the degradation threshold; `rolling_rmse_degradation_exceeded` did not trigger in this simulation.

## 5. Governance & Automated Retraining (Concluding Steps)

Using the monitoring utilities imported from `src/monitoring.py`, the workflow concludes with automated governance:

1. **Interactive Monitoring Dashboard (`generate_monitoring_dashboard`):** Generates a standalone HTML report visualizing feature distribution shifts, PSI scores, and rolling error trajectories.
2. **Retraining Triggers (`evaluate_retraining_triggers`):** The simulation recommends retraining because feature drift is `31.7%` (threshold `15%`) and maximum PSI is `5.90948` (threshold `0.25`). The rolling-RMSE trigger remains false; the labeled sample-volume trigger is true (`960` versus a `250` minimum).

The updated drift table, batch metrics, audit JSON, and dashboard are written to `reports/module7_feature_drift_report.csv`, `reports/module7_rolling_error_metrics.csv`, `reports/module7_monitoring_audit.json`, and `reports/module7_monitoring_dashboard.html`.