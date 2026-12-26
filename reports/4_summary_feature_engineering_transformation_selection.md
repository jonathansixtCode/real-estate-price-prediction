# Module 4 Summary: Feature Engineering, Transformation & Selection

## 1. Overview & Objectives
The primary objective of **Module 4** is to transform the cleaned Ames Housing datasets (`train_cleaned.csv` and `test_cleaned.csv` from Module 3) into a model-ready, leakage-free feature matrix via `src/feature_engineering.py` (`LeakageSafeFeaturePreprocessor`) and `notebooks/4_Feature_Engineering.ipynb`. All learned parameters (target-encoding medians, numeric imputation medians, skewness selection, categorical levels, `RobustScaler`, correlation/VIF pruning, and feature selection) are fitted **strictly on the training split**.

* **Input Datasets (loaded with `keep_default_na=False`):**
  * **Training Set:** `1,458` rows × `94` columns
  * **Test Set:** `1,459` rows × `93` columns
* **Excluded Operational Metadata / ID Columns:** `Id`, `renovation_contractor`, and `renovation_permit_id` (explicitly dropped prior to encoding to prevent high-cardinality overfitting).
* **Final Exported Matrices (`data/processed/`):** `X_train_selected.csv` (`1,458 × 60`), `y_train_log.csv` (`1,458`), and `X_test_selected.csv` (`1,459 × 60`).
* **Audit Artifacts (`data/engineered/`):** `module4_audit_report.json`, `feature_selection_ranking.csv`, and `vif_analysis.csv`.
* **Cross-Validation Note:** The exported CSVs are for final training/inspection only. During cross-validation (Module 5), `LeakageSafeFeaturePreprocessor` is re-fitted inside every fold on that fold's training rows only.

---

## 2. Domain-Driven Feature Construction (`17` Derived Features)
Using `construct_derived_features()`, **17 domain-specific features** are created:

### A. Area & Spatial Valuation Metrics
* **`TotalSF`:** `GrLivArea + TotalBsmtSF`
* **`GrLivArea_SqM` & `TotalSF_SqM`:** Metric conversions (`1 sq ft = 0.092903 m²`)
* **`Neighborhood_Median_PricePerSqM`:** Leave-one-out median price per square meter by `Neighborhood` on training rows (full training median on validation/test; global median fallback: **`$1,292.90/m²`**).

### B. Property Age, Garage & Renovation Indicators
* **`PropertyAge`:** `(YrSold - YearBuilt).clip(lower=0)`
* **`IsNewBuild`:** Binary indicator for `PropertyAge <= 2` (`13.8%` of training homes)
* **`YearsSinceRemodel`:** `(YrSold - YearRemodAdd).clip(lower=0)`
* **`IsRenovated`:** Binary indicator for `YearRemodAdd > YearBuilt` (`47.7%` of training homes)
* **`RemodelSpanYears`:** `(YearRemodAdd - YearBuilt).clip(lower=0)`
* **`HasGarage`:** Binary indicator (`1` if `GarageYrBlt > 0`, `0` otherwise)
* **`GarageAge`:** `(YrSold - GarageYrBlt).clip(lower=0)` when `HasGarage == 1`, else `0.0`. Module 3's sentinel `GarageYrBlt = 0.0` (81 garageless homes) is converted back to `NaN` so median imputation prevents extreme year-0 distortion in linear models.

### C. Functional Amenities, Ratios & Interaction Terms
* **`TotalBathrooms`:** `FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath`
* **`TotalPorchSF`:** Sum of `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, and `WoodDeckSF`
* **`LivingToLotRatio`:** `GrLivArea / LotArea` (zero-safe)
* **`InteriorAmenityCount`:** `Fireplaces + GarageCars + TotalBathrooms` *(renamed from `AmenityProximityScore` to avoid confusion with Module 1's spatial `amenity_composite_score`)*
* **`Qual_x_TotalSF` & `Qual_x_GrLivArea`:** Multiplicative quality-by-area interaction terms

---

## 3. Encoding, Skewness Normalization & Scaling

1. **Target Log-Transformation:** `log1p(SalePrice)` reduces target skewness from **`1.8813`** to **`0.1216`**.
2. **Explicit Ordinal Encoding (`20` columns, no substring matching):**
   * `ExterQual`, `ExterCond`, `BsmtQual`, `BsmtCond`, `HeatingQC`, `KitchenQual`, `FireplaceQu`, `GarageQual`, `GarageCond`, `PoolQC`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `GarageFinish`, `Functional`, `PavedDrive`, `Fence`, `LotShape`, `LandSlope`, `Utilities`.
   * Works consistently under both Pandas 2.x (`object`) and 3.x (`string`) dtypes.
   * **`Condition1`, `Condition2`, and `SaleCondition` remain nominal** and are One-Hot encoded (fixing the prior substring-matching bug on `"Cond"`).
3. **Nominal One-Hot Encoding (`25` columns):**
   * `MSSubClass` is explicitly cast to string and One-Hot encoded rather than log-transformed as a number.
   * Structural absence columns (`Alley`, `MasVnrType`, `GarageType`, `MiscFeature`, `renovation_type`) restore literal `"None"` before `pd.get_dummies(..., drop_first=True)`.
   * Total encoded feature count after dropping metadata IDs: **`244`** features (down from `1,063+` previously).
4. **Skewness Normalization & Scaling:**
   * **`47`** non-negative numeric columns with `|skew| > 0.75` (fit on train) receive `np.log1p`.
   * Continuous predictors are scaled with `RobustScaler` fit strictly on training data.

---

## 4. Multicollinearity Pruning & Feature Selection (Top-60)

1. **Pairwise Correlation Filter (`|r| > 0.90`):** Dropped **`29`** redundant features (including `amenity_composite_score`, `renovation_cost_usd`, `mortgage_rate_pct`, `local_price_index`, `unemployment_rate_pct`, `GrLivArea_SqM`, `TotalSF_SqM`, `PropertyAge`, `YearsSinceRemodel`, `HasGarage`, `GarageAge`, `Qual_x_TotalSF`, `Qual_x_GrLivArea`, and duplicate structural dummy columns).
2. **Iterative VIF Pruning (`VIF > 10.0`, top 80 candidates by `|corr(y)|`):** Dropped **`9`** features (`Fireplaces` [∞], `TotalSF` [68.59], `TotalBathrooms` [57.55], `GrLivArea` [28.92], `InteriorAmenityCount` [28.58], `YearBuilt` [16.81], `MasVnrArea` [14.11], `2ndFlrSF` [12.25], `GarageType_Attchd` [12.04]). Maximum remaining VIF across the candidate block: **`8.60`** (`<= 10.0`).
3. **Selection Criterion (`|Pearson r|` with `log1p(SalePrice)`):** Retained the **Top 60** surviving features, including **`3` Module 1 synthetic contextual features**: `distance_to_school_km`, `renovation_type_MajorStructural`, and `renovation_type_KitchenBath`.

*(Limitation Note — `days_on_market`: While not selected into the Top-60 here, historical `days_on_market` is a post-outcome variable unavailable at initial pre-listing valuation; see Data Dictionary and Module 6 notes.)*

---

## 5. Automated Verification
* `tests/test_feature_engineering.py` (**3/3 tests passing** in `real-estate-env`):
  1. `test_validation_targets_do_not_change_target_derived_features` (strict leave-one-out / no target leakage)
  2. `test_ordinal_mapping_preserves_nominal_condition_columns` (metadata exclusion, nominal `Condition1/2`, `SaleCondition`, `MSSubClass`, explicit ordinal columns)
  3. `test_garage_age_handles_zero_sentinel` (`HasGarage` and `GarageAge` on `GarageYrBlt = 0.0` / `NaN`)
