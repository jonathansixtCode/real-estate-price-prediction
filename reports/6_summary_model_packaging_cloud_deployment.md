# Module 6: Model Packaging, REST API & Cloud Deployment

**Project:** Ames Housing Price Prediction (`real-estate-price-prediction`)
**Phase:** Module 6 – Production Packaging, Inference Interface & Cloud Hosting
**Key Artifacts:** `src/deployment.py`, `models/ames_housing_bundle.joblib`, `models/model_metadata.json`, `app/api.py`, `app/streamlit_app.py`, `app/Dockerfile`, `app/render.yaml`, `app/requirements_deploy.txt`

---

## 1. Overview & Objectives

In Module 6, the **winning fold-safe model from Module 5 (`XGBRegressor`)** is packaged into a self-contained inference bundle and exposed via both a FastAPI REST API and an interactive Streamlit valuation app.

---

## 2. Model Packaging & Inference Pipeline (`src/deployment.py`)

### 2.1 Updated Production Bundle (`models/ames_housing_bundle.joblib`)

* **Model Architecture:** **`XGBRegressor`** (primary winner from Module 5; `LightGBM` and `RandomForestRegressor` retained as fallbacks).
* **Stored Feature Count:** `60` selected features (from the bug-free Module 1–4 pipeline).
* **Fold-Safe Pooled OOF RMSE (`log1p`):** **`0.13922`** *(note: pooled OOF RMSE; Module 5 reports the mean of per-fold RMSE values, `0.1386 ± 0.0150`)*.
* **Residual Calibration:** `residual_std_log = 0.13926`; empirical 95% residual interval `[-0.29380, 0.23814]` on the `log1p` scale.
* **Normalized `bundle_path`:** `models/ames_housing_bundle.joblib` in `models/model_metadata.json`.

### 2.2 Continuous Confidence & Prediction Intervals

`predict_with_confidence()` computes:

1. Back-transformed point estimate $\hat{y}_{\text{USD}} = \exp(\text{clip}(\hat{y}_{\log}, \text{max}=20)) - 1$.
2. Exact two-sided normal quantile $z = \Phi^{-1}(0.5 + (1 - \alpha)/2)$ using Python's built-in `statistics.NormalDist().inv_cdf(...)` — works accurately for **every** confidence level in `(0, 1)`, not just a fixed 4-value lookup table.
3. Automatic imputation of omitted inputs using stored training medians (`feature_medians`).

---

## 3. Generated Deployment Artifacts (`app/`)

| File                            | Purpose & Key Updates                                                                                                                                                                                                                                                                                                                                                                     |
| :------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app/api.py`                  | **FastAPI REST Service** (`/health`, `/features`, `/predict`, `/` → `/docs`) using modern `lifespan` startup hook and resolved bundle fallback path.                                                                                                                                                                                                                   |
| `app/streamlit_app.py`        | **Interactive Streamlit Web App** updated with real Top-60 sliders (`OverallQual`, `Neighborhood_Median_PricePerSqM`, `GarageCars`, `ExterQual`, `KitchenQual`, `GarageArea`, `TotalBsmtSF`, `1stFlrSF`, `FullBath`, `YearRemodAdd`, `distance_to_school_km`), corrected notebook filename (`6_Model_Deployment.ipynb`), and resolved bundle fallback path. |
| `app/requirements_deploy.txt` | Runtime manifest now includes **`xgboost>=2.0.0`** alongside `lightgbm>=4.3.0`, `fastapi`, `uvicorn`, `pydantic`, `streamlit`, `joblib`, `numpy`, `pandas`, `scikit-learn`.                                                                                                                                                                                     |
| `app/Dockerfile`              | Portable `python:3.10-slim` container (`libgomp1`, `EXPOSE 8000`, `uvicorn app.api:app`).                                                                                                                                                                                                                                                                                         |
| `app/render.yaml`             | Multi-service Render free-tier Blueprint (`ames-housing-valuation-api` + `ames-housing-valuation-ui`).                                                                                                                                                                                                                                                                                |

---

## 4. Local Verification (`notebooks/6_Model_Deployment.ipynb`)

Executed cleanly in `real-estate-env` (including FastAPI `TestClient` smoke tests):

* `GET /health` → **`200 OK`** (`{"status": "healthy", "model_loaded": "True"}`)
* `GET /features` → **`200 OK`** (`n_features = 60`)
* `POST /predict` (`confidence_level = 0.95`, `{"OverallQual": 1.0, "1stFlrSF": 0.8, "GarageCars": 1.0}`) → **`200 OK`**:
  ```json
  {
    "estimated_price_usd": 205246.48,
    "confidence_level": 0.95,
    "confidence_range_usd": {
      "lower_bound": 156218.85,
      "upper_bound": 269660.8
    },
    "log_prediction": 12.23197,
    "model_type": "XGBRegressor"
  }
  ```
* **Continuous CI Width Check:** `85% CI width = $82,846.20` < `95% CI width = $113,441.95` (passed).

---

## 5. Cloud Deployment Links & Redeployment Note

* **Streamlit UI:** https://ames-housing-valuation-ui.onrender.com
* **FastAPI Docs:** https://ames-housing-valuation-api.onrender.com/docs

### Known Usability Limitation (for Module 8)

Both the API and Streamlit UI accept **scaled `RobustScaler` units** (`0.0` = Ames training median) rather than raw property attributes (e.g., `sq ft`, room counts). Adding a raw-input preprocessing layer in production is highlighted as a high-value future improvement.
