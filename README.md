# Real Estate Price Prediction (`real-estate-price-prediction`)

An end-to-end Business Analytics and Machine Learning application that estimates residential property market values with prediction confidence intervals. Spanning synthetic data augmentation, exploratory analysis, feature engineering, regression modeling, cloud deployment, and production drift monitoring.

---

## 1. Business Problem & Objective

Real estate listing platforms, sellers, and buyers need a fast, defensible estimate of a property's fair market value prior to a formal appraisal. Overpricing deters qualified buyers and increases time-on-market, while underpricing leaves equity on the table.

**Core Business Question:**

> *"Given a property's structural characteristics, neighborhood context, and macroeconomic conditions, what is its estimated fair market price, and how confident is that estimate?"*

---

## 2. Deliverables & Grading Navigation Guide (For Instructors)

To facilitate quick review and grading across all 8 project modules, the table below maps each required project deliverable to its exact location in this repository and cloud environment:

| Deliverable | Format | Location / Live Link | Description |
| :--- | :--- | :--- | :--- |
| **1. Source Code (Notebooks & Scripts)** | GitHub Repository (`.ipynb`, `.py`) | `notebooks/1_data_generation.ipynb` – `notebooks/7_Model_Monitoring.ipynb`<br>`src/*.py` & `app/*.py` | Complete modular Python pipeline and sequential Jupyter notebooks covering Modules 1–7 without AutoML/no-code tools. |
| **2. Data Dictionary** | Markdown (`.md`) | [`data_dictionary_synthetic_contextual_features.md`](./data_dictionary_synthetic_contextual_features.md) | Full schema, data types, units, valid ranges, and simulation/business logic for all **13 synthetic contextual features**. |
| **3. Deployed Valuation UI (Live Demo)** | Live Web App (Streamlit) | [https://ames-housing-valuation-ui.onrender.com](https://ames-housing-valuation-ui.onrender.com) | Interactive property valuation tool for agents and buyers with real-time price estimates and calibrated confidence ranges (`app/streamlit_app.py`). |
| **4. Deployed REST API (Live Service)** | Live API (FastAPI) | [https://ames-housing-valuation-api.onrender.com/docs](https://ames-housing-valuation-api.onrender.com/docs)<br>Endpoints: `/health`, `/features`, `/predict` | Containerized FastAPI inference service returning point estimates and continuous 50%–99% confidence intervals (`app/api.py`, configured via `app/render.yaml`). |
| **5. Model Monitoring & Drift Report** | Notebook & HTML/CSV Reports | [`notebooks/7_Model_Monitoring.ipynb`](./notebooks/7_Model_Monitoring.ipynb)<br>[`reports/module7_monitoring_dashboard.html`](./reports/module7_monitoring_dashboard.html) | Tracks covariate drift (discrete/continuous PSI, KS-test, Wasserstein), batch & sliding-window rolling RMSE/MAE, and automated retraining triggers (`src/monitoring.py`). |
| **6. Final Report & Presentation Slides** | DOCX (→ PDF) & PPTX | [`reports/Final Report and Slides/RealEstate_House_Price_Prediction_final_report.docx`](./reports/Final%20Report%20and%20Slides/RealEstate_House_Price_Prediction_final_report.docx)<br>[`reports/Final Report and Slides/Real_Estate_Price_Prediction_Presentation.pptx`](./reports/Final%20Report%20and%20Slides/Real_Estate_Price_Prediction_Presentation.pptx) | Executive report and slide deck summarizing methodology, modeling benchmarks, pricing strategy recommendations, and limitations (Module 8). |
| **7. Module Technical Summaries** | Markdown (`.md`) | [`reports/1_summary_...md`](./reports/) – [`reports/7_summary_...md`](./reports/) | Detailed stage-by-stage technical and business documentation for each module. |

*(Note: Because the web services are hosted on Render's free tier, the first HTTP request after a period of inactivity may take ~30–50 seconds while the container spins up.)*

---

## 3. Repository Structure

```text
real-estate-price-prediction/
├── app/
│   ├── api.py                   # FastAPI inference service returning price + confidence interval
│   ├── streamlit_app.py         # Interactive Streamlit valuation dashboard for agents & buyers
│   ├── Dockerfile               # Container definition for cloud deployment
│   ├── render.yaml              # Render Blueprint configuration (API + UI services)
│   └── requirements_deploy.txt  # Lightweight production runtime dependencies
├── data/
│   ├── train.csv                # Base Kaggle Ames Housing training dataset (n = 1,460)
│   ├── test.csv                 # Base Kaggle Ames Housing test dataset (n = 1,459)
│   ├── processed/               # Augmented, cleaned, and model-ready feature matrices
│   └── engineered/              # Feature rankings, VIF diagnostics, and audit reports
├── figures/                     # EDA, cleaning, and multicollinearity visualizations
├── models/
│   ├── ames_housing_bundle.joblib # Serialized production model, feature schema & residual calibration
│   └── model_metadata.json      # Model version, baseline metrics & feature schema
├── notebooks/
│   ├── 1_data_generation.ipynb     # Module 1: Synthetic contextual feature generation
│   ├── 2_data_analysis.ipynb       # Module 2: Exploratory Data Analysis (EDA) & price drivers
│   ├── 3_data_cleaning.ipynb       # Module 3: Missing value imputation, outlier treatment & standardization
│   ├── 4_Feature_Engineering.ipynb # Module 4: Derived features, encoding, scaling & VIF selection
│   ├── 5_Modeling_Evaluation.ipynb # Module 5: Model benchmarking, k-fold CV & residual analysis
│   ├── 6_Model_Deployment.ipynb    # Module 6: Model bundling, local inference & API smoke tests
│   └── 7_Model_Monitoring.ipynb    # Module 7: Data drift detection, rolling error tracking & triggers
├── reports/
│   ├── Final Report and Slides/          # Final executive report (DOCX) and slide deck (PPTX)
│   ├── 1_summary_...md – 7_summary_...md # Stage-by-stage technical & business summaries
│   ├── module5_cv_benchmark.csv          # 6-model 5-fold cross-validation benchmark metrics
│   ├── module5_residual_diagnostics.json # Residual normality, Breusch-Pagan & bias diagnostics
│   ├── module7_monitoring_dashboard.html # Standalone HTML governance & drift dashboard
│   ├── module7_monitoring_audit.json     # Automated retraining trigger audit summary
│   ├── module7_feature_drift_report.csv  # PSI, KS-test & Wasserstein drift metrics
│   ├── module7_batch_error_metrics.csv   # Weekly batch RMSE/MAE/MAPE/R² tracking
│   ├── module7_rolling_error_metrics.csv # 180-sale sliding-window rolling RMSE/MAE tracking
│   └── figures/                          # Modeling, residual, drift, and rolling error charts
├── submissions/
│   └── module5_predictions.csv           # Test-set SalePrice predictions (n = 1,459)
├── tests/
│   └── test_feature_engineering.py       # Unit tests for leakage safety, encoding & GarageAge
├── src/
│   ├── data_generation.py       # Reproducible synthetic feature simulation
│   ├── eda_analysis.py          # Statistical summaries & plotting helpers
│   ├── data_cleaning.py         # Preprocessing & data quality pipeline
│   ├── feature_engineering.py   # Feature creation, transformation & selection
│   ├── modeling.py              # Model training, cross-validation & evaluation
│   ├── deployment.py            # Model bundling & inference helpers
│   └── monitoring.py            # Drift detection, HTML report & retraining trigger logic
├── data_dictionary_synthetic_contextual_features.md # Documentation of all 13 synthetic features
├── requirements.txt             # Full development & modeling dependencies
└── README.md                    # Project overview, deliverables map, and usage guide
```

---

## 4. End-to-End Pipeline Overview

| Module | Focus Area | Key Highlights |
| :--- | :--- | :--- |
| **1. Data Generation** | Business Understanding & Synthetic Data | Enriches the Kaggle Ames Housing dataset with **13 synthetic contextual features** (amenity distances, renovation history, days-on-market, mortgage rates, local price index, unemployment rate). Documented in `data_dictionary_synthetic_contextual_features.md`. |
| **2. EDA** | Exploratory Data Analysis | Analyzes `SalePrice` skewness, neighborhood price tiers, structural correlations, and bivariate relationships (`figures/`). |
| **3. Data Cleaning** | Preprocessing & Outlier Handling | Resolves structural vs. random missing values, standardizes categorical labels, and treats extreme outliers with documented before/after comparisons. |
| **4. Feature Engineering** | Transformation & Selection | Constructs domain features and applies fold-local target encoding, imputation, scaling, VIF filtering, and feature selection; exports full-training features for final train/test use. |
| **5. Modeling & Evaluation** | Regression Benchmarking | Compares **6 regressors** (Linear, Ridge, Lasso, Random Forest, XGBoost, LightGBM) via fold-safe 5-fold CV. Winner: **`XGBoost Regressor`** (`RMSE_log = 0.1386 ± 0.0150`, `MAPE = 9.86%`, `R²_log = 0.8760`) — meeting all Module 1 KPI targets. |
| **6. Cloud Deployment** | FastAPI & Streamlit on Render | Packages the fold-safely evaluated **`XGBRegressor`** bundle (`ames_housing_bundle.joblib`, 60 features, pooled OOF `RMSE_log = 0.13922`) into a REST API (`app/api.py`) and interactive Streamlit web app (`app/streamlit_app.py`), deployed via `app/render.yaml`. |
| **7. Model Monitoring** | Drift & Retraining Governance | Simulates 8 weekly production batches, monitors feature drift (discrete/continuous PSI, KS-test, Wasserstein distance), tracks batch and 180-sale sliding-window rolling error (`RMSE`/`MAE`), generates an HTML governance dashboard, and evaluates automated retraining triggers. |
| **8. Strategy & Reporting** | Pricing Recommendations & Synthesis | Translates model findings into tiered confidence pricing strategies, renovation ROI guidelines, and human-in-the-loop governance rules. |

---

## 5. Quickstart & Local Setup

### Prerequisites

* Python 3.10+
* `pip` or `conda`

### Installation

```bash
git clone https://github.com/jonathansixtCode/real-estate-price-prediction.git
cd real-estate-price-prediction

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Pipeline

Run the notebooks sequentially inside `notebooks/` (`1_data_generation.ipynb` through `7_Model_Monitoring.ipynb`) from the repository root (or inside `notebooks/`), or import the modular Python pipeline directly from `src/`.

To run the automated feature engineering unit tests:

```bash
python -m unittest discover -s tests -v
```

*(Note: `evidently` is optional for Module 7; when unavailable, `src/monitoring.py` automatically generates the standalone built-in HTML governance dashboard.)*

---

## 6. Running the Valuation App Locally

### 1. Start the FastAPI Backend

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

* Interactive API documentation (Swagger UI): `http://localhost:8000/docs`

### 2. Start the Streamlit Valuation Interface

```bash
streamlit run app/streamlit_app.py
```

* Web interface: `http://localhost:8501`

---

## 7. Cloud Deployment (Render)

The application is configured for multi-service deployment on **Render** via `app/render.yaml`:

* **API Service (`ames-housing-valuation-api`):** [https://ames-housing-valuation-api.onrender.com/docs](https://ames-housing-valuation-api.onrender.com/docs) — Serves real-time price predictions and confidence intervals over HTTP.
* **UI Service (`ames-housing-valuation-ui`):** [https://ames-housing-valuation-ui.onrender.com](https://ames-housing-valuation-ui.onrender.com) — Provides an agent/buyer-facing property valuation interface backed directly by the serialized model bundle (`models/ames_housing_bundle.joblib`).

---

## 8. License & Academic Context

Developed as an end-to-end Business Analytics group project demonstrating the full lifecycle of a machine learning valuation product—from raw data augmentation to cloud deployment and post-deployment monitoring.
