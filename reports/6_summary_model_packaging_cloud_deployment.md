# Module 6: Model Packaging, REST API & Cloud Deployment

**Project:** Ames Housing Price Prediction (`real-estate-price-prediction`)

**Phase:** Module 6 – Production Packaging, Inference Interface & Cloud Hosting

**Key Artifacts:** `src/deployment.py`, `models/ames_housing_bundle.joblib`, `models/model_metadata.json`, `app/api.py`, `app/streamlit_app.py`, `app/Dockerfile`, `app/render.yaml`, `app/requirements_deploy.txt`

## 1. Overview & Objectives

In Module 6, the model selected by the deployment fallback was packaged into a reproducible inference bundle and deployment artifacts were prepared. The local bundle was not redeployed to the cloud in this reassessment. The primary objective was to expose the model through standardized interfaces both as a REST API for automated systems and as an interactive web application for end users such as real estate agents and prospective home buyers.

## 2. Model Packaging & Inference Pipeline (`src/deployment.py`)

To guarantee consistent predictions without feature drift between training and production, all required artifacts were serialized into a self-contained model bundle (`models/ames_housing_bundle.joblib`).

### 2.1 Reassessed Bundle Status

* **Stored Model Architecture:** `RandomForestRegressor`, selected by the existing fallback because LightGBM and XGBoost are unavailable in this environment.
* **Stored Feature Count:** $60$
* **Fold-safe pooled OOF RMSE (`log1p`):** `0.15730`. This is the pooled out-of-fold RMSE stored by the bundle builder; Module 5 reports the mean of per-fold RMSE values (`0.1567` for Random Forest), so the aggregation differs.
* **Updated calibration:** residual standard deviation `0.15734`; empirical 95% residual interval `[-0.33422, 0.29551]` on the log scale.
* The earlier LightGBM `0.13207` baseline, residual calibration, and sample response were produced by the pre-fix pipeline and are not valid post-fix claims. The current local bundle and metadata have been rebuilt from raw augmented training data using fold-local cleaning, target encoding, imputation, scaling, and feature selection.
* The bundle is local to this worktree. No live Render service was redeployed, and the notebook's local FastAPI smoke test was skipped because FastAPI/httpx are unavailable in the environment.

### 2.2 Calibrated Confidence & Prediction Intervals

Because real estate valuations in practice require quantifying uncertainty alongside a point estimate, the `predict_with_confidence()` function computes the following for each request:

1. The log-scale point prediction $\hat{y}_{\log}$ and its back-transformation into US dollars via $\hat{y}_{\text{USD}} = \exp(\hat{y}_{\log}) - 1$.
2. A calibrated prediction interval derived from the out-of-fold residual standard deviation $\sigma_{\log}$ and the requested confidence level ($1 - \alpha \in \{0.80, 0.90, 0.95, 0.99\}$):

$$
\text{Lower Bound}_{\text{USD}} = \exp(\hat{y}_{\log} - z \cdot \sigma_{\log}) - 1, \quad \text{Upper Bound}_{\text{USD}} = \exp(\hat{y}_{\log} + z \cdot \sigma_{\log}) - 1
$$

3. Automatic imputation of omitted input features using the training medians (`feature_medians`) stored inside the bundle, ensuring partial feature payloads are handled robustly.

## 3. Project Structure & Deployment Artifacts (`app/`)

All files generated for production inference and cloud deployment were organized cleanly inside the `app/` directory:

| File                            | Purpose & Functionality                                                                                                                                                                |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app/api.py`                  | **FastAPI REST Service** exposing `/health`, `/features`, and `/predict`, including an automatic redirect from `/` to `/docs`.                                         |
| `app/streamlit_app.py`        | **Interactive Streamlit Web App** (*Ames Property Valuation Studio*) featuring sliders for key value drivers, selectable confidence levels, and visual valuation range charts. |
| `app/requirements_deploy.txt` | Lightweight runtime dependency manifest (`fastapi`, `uvicorn`, `pydantic`, `streamlit`, `joblib`, `numpy`, `pandas`, `scikit-learn`, `lightgbm`).                    |
| `app/Dockerfile`              | Container definition based on `python:3.10-slim` (including `libgomp1` for LightGBM) for portable containerized deployment.                                                        |
| `app/render.yaml`             | Infrastructure-as-Code Blueprint defining the multi-service cloud deployment on Render.                                                                                                |

## 4. Existing Cloud Links (Not Redeployed After the Fix)

The links below refer to the prior Render deployment. They were not redeployed with the fold-safe Random Forest bundle in this work, so their live model and responses may still reflect the pre-fix LightGBM bundle.

### 4.1 Live URLs

* **Interactive User Interface (Streamlit UI):**

  [https://ames-housing-valuation-ui.onrender.com](https://ames-housing-valuation-ui.onrender.com)
* **REST API & Interactive Swagger Documentation (FastAPI):**

  [https://ames-housing-valuation-api.onrender.com](https://ames-housing-valuation-api.onrender.com) *(automatically redirects to `/docs`)*
* **API Health-Check Endpoint:**

  [https://ames-housing-valuation-api.onrender.com/health](https://ames-housing-valuation-api.onrender.com/health)
* **API Feature Schema Endpoint:**

  [https://ames-housing-valuation-api.onrender.com/features](https://ames-housing-valuation-api.onrender.com/features)

*(Note regarding the Cloud Free Tier: After periods of inactivity, free web instances spin down into sleep mode. The initial request after an idle period may therefore take approximately 30–60 seconds for a cold start.)*

### 4.2 Historical API Response (`POST /predict`)

The following response was recorded from the prior deployment and is retained only as historical context; it does not verify the current local bundle:

* **Sample Request (`POST /predict`):**

  ```json
  {
    "features": {
      "OverallQual": 1.0,
      "TotalSF": 0.8
    },
    "confidence_level": 0.95
  }
  ```
* **Live Response (`HTTP 200 OK`):**

  ```json
  {
    "estimated_price_usd": 180229.45,
    "confidence_level": 0.95,
    "confidence_range_usd": {
      "lower_bound": 139116.96,
      "upper_bound": 233491.6
    },
    "log_prediction": 12.10199,
    "model_type": "LGBMRegressor"
  }
  ```

## 5. Key Takeaways from Module 6

1. **Self-Contained Model Bundles Prevent Skew:** Storing the trained estimator, exact feature ordering, training medians, min/max bounds, and residual statistics in a single `.joblib` bundle decouples inference from the training pipeline.
2. **Path Resilience Across Local & Cloud Environments:** Dynamic path resolution (`resolve_bundle_path()`) combined with environment variable configuration (`MODEL_BUNDLE_PATH`) allows both `uvicorn app.api:app` and `streamlit run app/streamlit_app.py` to run seamlessly on Windows locally and inside Linux cloud containers without code modifications.
3. **Decoupling API and UI Improves Maintainability:** Hosting the FastAPI backend and Streamlit frontend as two independent web services enables separate testing, monitoring, and scaling for programmatic consumers and human end users.
