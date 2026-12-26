# Module 2: Exploratory Data Analysis (EDA) – Key Findings & Results

**Project:** House Price Prediction for a Real Estate Listing Platform (Ames, Iowa)  
**Pipeline & Artifacts:** `src/eda_analysis.py` (`run_module2_eda`), `notebooks/2_data_analysis.ipynb`, 6 EDA figures in `figures/`

---

## 1. Dataset Overview & Structure

* **Datasets:** The updated Module 1 augmented datasets `data/processed/train_augmented.csv` (`1,460 × 94`) and `data/processed/test_augmented.csv` (`1,459 × 93`) were analyzed.
  * When loaded by `load_augmented_data()`, 6 EDA helper columns are appended to the training DataFrame (`LogSalePrice`, `PropertyAge`, `YearsSinceRemod`, `PricePerSqFt`, `renovation_type_clean`, `AgeCohort`) → `1,460 × 100`.
  * **Temporal data anomaly noted:** `1` training record has `YearRemodAdd > YrSold`; `YearsSinceRemod` is clipped at `0` for EDA and flagged for deterministic correction in Module 3.
* **Missing Values Overview (Bridge to Module 3):** Total `NaN` counts upon default Pandas load are **`9,824`** in `train` and **`9,978`** in `test`, dominated by structural absences:
  * Highest missingness columns: `PoolQC` (`99.52%` / `99.79%`), `MiscFeature` (`96.30%` / `96.50%`), `Alley` (`93.77%` / `92.67%`), `Fence` (`80.75%` / `80.12%`), `MasVnrType` (`59.73%` / `61.27%`), `FireplaceQu` (`47.26%` / `50.03%`), synthetic renovation metadata (`renovation_type`, `renovation_contractor`, `renovation_permit_id`: `45.55%` / `47.98%` where `has_renovation == 0`), `LotFrontage` (`17.74%` / `15.56%`), and garage attributes (`5.55%` / `5.35%`).

---

## 2. Target Variable Analysis (`SalePrice` & `LogSalePrice`)

* **Distribution Shape:** Raw `SalePrice` exhibits strong positive (right) skewness (`1.8829`) and high kurtosis (`6.5363`). Applying `log1p(SalePrice)` reduces skewness to `0.1213` and kurtosis to `0.8095`.
* **Summary Statistics & IQR Outlier Thresholds (`SalePrice`, $n = 1,460$):**
  * **Mean / Std:** `$180,921.20` / `$79,442.50`
  * **Median:** `$163,000.00`
  * **Q1 / Q3 / IQR:** `$129,975.00` / `$214,000.00` / `$84,025.00`
  * **Min / Max:** `$34,900.00` / `$755,000.00`
  * **IQR Lower / Upper Fence:** `$3,937.50` / `$340,037.50`
  * **IQR Outliers:** `61` observations (`4.18%`)

---

## 3. Structural & Synthetic Feature Distributions (`n = 1,460`)

| Feature | Mean | Std | Median | IQR | Min | Max | Skewness | Kurtosis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SalePrice` | 180,921.196 | 79,442.503 | 163,000.000 | 84,025.000 | 34,900.000 | 755,000.000 | 1.883 | 6.536 |
| `LogSalePrice` | 12.024 | 0.399 | 12.002 | 0.499 | 10.460 | 13.534 | 0.121 | 0.810 |
| `GrLivArea` | 1,515.464 | 525.480 | 1,464.000 | 647.250 | 334.000 | 5,642.000 | 1.367 | 4.895 |
| `TotalBsmtSF` | 1,057.429 | 438.705 | 991.500 | 502.500 | 0.000 | 6,110.000 | 1.524 | 13.250 |
| `LotArea` | 10,516.828 | 9,981.265 | 9,478.500 | 4,048.000 | 1,300.000 | 215,245.000 | 12.208 | 203.243 |
| `PropertyAge` | 36.548 | 30.250 | 35.000 | 46.000 | 0.000 | 136.000 | 0.609 | -0.437 |
| `distance_to_school_km` | 1.077 | 0.267 | 1.056 | 0.339 | 0.426 | 2.410 | 1.028 | 2.766 |
| `distance_to_hospital_km` | 2.305 | 0.594 | 2.274 | 0.666 | 0.971 | 5.104 | 0.655 | 1.622 |
| `distance_to_transit_km` | 0.473 | 0.157 | 0.455 | 0.172 | 0.080 | 1.236 | 1.131 | 3.022 |
| `amenity_composite_score` | 69.187 | 7.919 | 69.805 | 8.805 | 29.730 | 86.160 | -1.340 | 3.901 |
| `renovation_cost_usd` | 10,764.220 | 16,633.159 | 6,297.715 | 13,017.087 | 0.000 | 125,000.000 | 2.615 | 8.887 |
| `days_on_market` | 40.496 | 21.131 | 36.000 | 24.000 | 9.000 | 209.000 | 1.728 | 5.517 |
| `mortgage_rate_pct` | 5.776 | 0.674 | 6.060 | 1.310 | 4.510 | 6.560 | -0.594 | -1.346 |
| `local_price_index` | 98.933 | 4.629 | 99.945 | 9.612 | 90.760 | 105.110 | -0.341 | -1.543 |
| `unemployment_rate_pct` | 4.656 | 1.058 | 4.140 | 2.220 | 3.400 | 6.440 | 0.533 | -1.566 |

* **Heavily Right-Skewed Features:** `LotArea` (skew `12.208`), `renovation_cost_usd` (`2.615`), `days_on_market` (`1.728`), `TotalBsmtSF` (`1.524`), `GrLivArea` (`1.367`).
* **Mildly Skewed / Platykurtic Macro Features:** `mortgage_rate_pct`, `local_price_index`, and `unemployment_rate_pct` reflect bounded 2006–2010 regimes.

---

## 4. Outlier & Anomaly Detection (`GrLivArea > 4,000 sq ft`)

| Property ID | Neighborhood | `OverallQual` | `GrLivArea` (sq ft) | `SalePrice` | `SaleCondition` | Assessment |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **524** | Edwards | 10 | 4,676 | `$184,750` | Partial | **Extreme Anomaly (Remove in train)** – Disproportionately low price; high-leverage outlier. |
| **692** | NoRidge | 10 | 4,316 | `$755,000` | Normal | **Valid Luxury Property (Keep)** – Aligns with size/quality trajectory. |
| **1183** | NoRidge | 10 | 4,476 | `$745,000` | Abnorml | **Valid Luxury Property (Keep)** – Consistent with affluent `NoRidge` neighborhood. |
| **1299** | Edwards | 10 | 5,642 | `$160,000` | Partial | **Extreme Anomaly (Remove in train)** – Largest area at very low price; distorts linear slopes. |

---

## 5. Correlations with `SalePrice` & `LogSalePrice`

### Top 12 Overall Correlates
| Feature | Pearson `r` (`SalePrice`) | Spearman `ρ` (`SalePrice`) | Pearson `r` (`LogSalePrice`) | p-value |
| :--- | ---: | ---: | ---: | ---: |
| `OverallQual` | +0.7910 | +0.8098 | +0.8172 | `2.19e-313` |
| `GrLivArea` | +0.7086 | +0.7313 | +0.7009 | `4.52e-223` |
| `GarageCars` | +0.6404 | +0.6907 | +0.6806 | `2.50e-169` |
| `GarageArea` | +0.6234 | +0.6494 | +0.6509 | `5.27e-158` |
| `TotalBsmtSF` | +0.6136 | +0.6027 | +0.6121 | `9.48e-152` |
| `1stFlrSF` | +0.6059 | +0.5754 | +0.5970 | `5.39e-147` |
| `FullBath` | +0.5607 | +0.6360 | +0.5948 | `1.24e-121` |
| `TotRmsAbvGrd` | +0.5337 | +0.5326 | +0.5344 | `2.77e-108` |
| `PropertyAge` | -0.5234 | -0.6501 | -0.5873 | `1.86e-103` |
| `YearBuilt` | +0.5229 | +0.6527 | +0.5866 | `2.99e-103` |
| `YearsSinceRemod` | -0.5091 | -0.5766 | -0.5681 | `4.30e-97` |
| `YearRemodAdd` | +0.5071 | +0.5712 | +0.5656 | `3.16e-96` |

### All 10 Numeric Synthetic Contextual Features
| Feature | Pearson `r` (`SalePrice`) | Spearman `ρ` (`SalePrice`) | Pearson `r` (`LogSalePrice`) | p-value |
| :--- | ---: | ---: | ---: | ---: |
| `renovation_cost_usd` | +0.3688 | +0.0734 | +0.3240 | `2.87e-48` |
| `distance_to_school_km` | -0.3264 | -0.3090 | -0.3230 | `1.37e-37` |
| `amenity_composite_score` | +0.1456 | +0.0878 | +0.1206 | `2.28e-08` |
| `days_on_market` | -0.1355 | -0.1429 | -0.1527 | `2.01e-07` |
| `has_renovation` | -0.0862 | -0.1545 | -0.1339 | `9.72e-04` |
| `distance_to_transit_km` | -0.0699 | -0.0004 | -0.0525 | `7.54e-03` |
| `distance_to_hospital_km` | -0.0675 | +0.0014 | -0.0217 | `9.91e-03` |
| `mortgage_rate_pct` | +0.0293 | +0.0448 | +0.0401 | `2.64e-01` |
| `local_price_index` | +0.0273 | +0.0266 | +0.0376 | `2.96e-01` |
| `unemployment_rate_pct` | -0.0245 | -0.0343 | -0.0379 | `3.49e-01` |

*(Direct relationship plots for both `SalePrice vs. distance_to_school_km` and `SalePrice vs. amenity_composite_score` are shown in `figures/fig5_bivariate_relationships.png`.)*

---

## 6. Stratified Price Comparisons & Kruskal-Wallis Tests

All tested dimensions show statistically significant price stratification ($p \ll 0.001$):

| Dimension | Kruskal-Wallis `H` | p-value | Highest Median Segment | Lowest Median Segment |
| :--- | ---: | ---: | :--- | :--- |
| **`OverallQual`** | `966.10` | `3.51e-202` | Qual 10: `$432,390` (`n=18`) | Qual 1: `$50,150` (`n=2`) |
| **`Neighborhood`** (25) | `868.53` | `6.70e-168` | `NridgHt`: `$315,000`, `NoRidge`: `$301,500`, `StoneBr`: `$278,000` | `MeadowV`: `$88,000`, `IDOTRR`: `$103,000`, `BrDale`: `$106,000` |
| **`AgeCohort`** | `664.00` | `2.17e-142` | `0-10 yrs`: `$219,355` (`n=434`) | `75+ yrs`: `$120,500` (`n=201`) |
| **`renovation_type`** | `329.59` | `3.92e-71` | `Major_Structural`: `$304,400` (`n=42`) | `Cosmetic`: `$135,000` (`n=492`) |
| **`HouseStyle`** | `185.43` | `1.39e-36` | `2.5Fin`: `$194,000` (`n=8`), `2Story`: `$190,000` (`n=445`) | `1.5Unf`: `$111,250` (`n=14`) |
| **`BldgType`** | `69.80` | `2.50e-14` | `TwnhsE`: `$172,200` (`n=114`), `1Fam`: `$167,900` (`n=1,220`) | `2fmCon`: `$127,500` (`n=31`) |

### Age & Quality Confounding Check (`renovation_type`)
`Cosmetic` renovations have a lower median `SalePrice` (`$135,000`) than unrenovated homes (`None`: `$176,000`) due to **Simpson's paradox / age confounding**:

| `renovation_type` | Count | Mean `SalePrice` | Median `SalePrice` | Mean `PropertyAge` | Mean `OverallQual` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Cosmetic` | 492 | `$139,086.09` | `$135,000` | `56.83` yrs | `5.15` |
| `Kitchen_Bath` | 261 | `$218,259.06` | `$191,000` | `38.22` yrs | `6.93` |
| `Major_Structural` | 42 | `$320,398.48` | `$304,400` | `15.50` yrs | `8.33` |
| `None` | 665 | `$188,409.38` | `$176,000` | `22.21` yrs | `6.34` |

---

## 7. Multicollinearity Audit (`|r| >= 0.70` & Intercept-Adjusted VIF)

* **Note on dropped rows:** Intercept-adjusted VIF dropped `81` rows with missing values (`GarageYrBlt = NaN` for homes without a garage; `n = 1,379` complete rows analyzed).
* **Key High-Correlation Clusters (`15` pairs with `|r| >= 0.70`):**
  1. **Macroeconomic cluster:** `mortgage_rate_pct` ↔ `unemployment_rate_pct` (`0.9695`), `mortgage_rate_pct` ↔ `local_price_index` (`0.9652`), `local_price_index` ↔ `unemployment_rate_pct` (`0.9643`), and `YrSold` vs. all three (`0.8982–0.9380`).
  2. **Amenity cluster (exact linear dependence):** `amenity_composite_score` vs. `distance_to_transit_km` (`0.9360`), `distance_to_hospital_km` (`0.9098`), `distance_to_school_km` (`0.8449`); also `hospital` ↔ `transit` (`0.7641`) and `school` ↔ `hospital` (`0.7142`).
  3. **Structural cluster:** `GarageCars` ↔ `GarageArea` (`0.8825`), `YearBuilt` ↔ `GarageYrBlt` (`0.8257`), `GrLivArea` ↔ `TotRmsAbvGrd` (`0.8255`), `TotalBsmtSF` ↔ `1stFlrSF` (`0.8195`).

### Severe VIF Features (`VIF >= 10`)
| Feature | VIF | Severity | Root Cause |
| :--- | ---: | :--- | :--- |
| `amenity_composite_score` | `881,320.23` | Severe | Exact linear combination of the 3 distances (finite only due to 2-decimal rounding) |
| `distance_to_transit_km` | `219,562.16` | Severe | Exact linear amenity cluster |
| `distance_to_hospital_km` | `102,338.35` | Severe | Exact linear amenity cluster |
| `distance_to_school_km` | `64,866.55` | Severe | Exact linear amenity cluster |
| `GrLivArea` | `180.80` | Severe | Sum identity (`1stFlrSF + 2ndFlrSF + LowQualFinSF`) |
| `2ndFlrSF` | `130.17` | Severe | Structural sum identity |
| `1stFlrSF` | `103.72` | Severe | Structural sum identity |
| `mortgage_rate_pct` | `22.03` | Severe | Annual 2006–2010 macro co-movement |
| `unemployment_rate_pct` | `21.09` | Severe | Annual 2006–2010 macro co-movement |
| `local_price_index` | `18.72` | Severe | Annual 2006–2010 macro co-movement |

All remaining audited features (`YearBuilt`, `GarageYrBlt`, `GarageCars`, `GarageArea`, `TotalBsmtSF`, `TotRmsAbvGrd`, `OverallQual`, `FullBath`, `YearRemodAdd`, `renovation_cost_usd`, `days_on_market`) exhibit `VIF < 5` (`Low`).

---

## 8. Key Takeaways for Feature Engineering & Modeling
1. **Target & Feature Transformations:** Apply `log1p` to `SalePrice` (`skew: 1.883 → 0.121`) and heavily skewed predictors (`LotArea`, `GrLivArea`, `TotalBsmtSF`, `renovation_cost_usd`, `days_on_market`).
2. **Domain-Informed Imputation:** Separate structural absence (`None` / `0`) from true missing values in Module 3.
3. **Outlier & Temporal Fixes:** Remove `Id 524` and `Id 1299` in training only, and fix `YearRemodAdd > YrSold` (1 row in train).
4. **Multicollinearity Pruning:** In Module 4, drop redundant members of the exact amenity cluster, floor-area sum cluster, and tightly collinear macro cluster prior to fitting linear/regularized models.
