# Module 3 Summary: Data Cleaning & Preprocessing

## 1. Overview & Dataset Dimensions

In Module 3, the updated Module 1 augmented datasets (`train_augmented.csv` and `test_augmented.csv`) were cleaned and preprocessed via `src/data_cleaning.py` (`run_module3_cleaning(...)`) and `notebooks/3_data_cleaning.ipynb`. All statistical thresholds (imputation medians/modes, winsorization caps) were fitted strictly on the training set and applied to the test set to prevent data leakage.

| Metric | Train (Before) | Train (After) | Test (Before) | Test (After) | Change / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Row Count ($n$)** | 1,460 | 1,458 | 1,459 | 1,459 | `-2` leverage outliers removed from Train only |
| **Column Count** | 94 | 94 | 93 | 93 | All structural + 13 synthetic features preserved |
| **Missing Values (Cells)** | 9,824 | 0* | 9,978 | 0* | 100% resolved (`keep_default_na=False` on CSV reload) |
| **Exact / ID / Feature Duplicates** | 0 | 0 | 0 | 0 | No duplicates found |
| **Standardized Categories (Cells)** | — | 4,233 | — | 4,215 | Canonical naming & typos unified |
| **Deterministic Logic Fixes (Checks)** | — | 3 | — | 7 | Temporal, typo, masonry & phantom-garage fixes |
| **Winsorized Values** | — | 16 (`8 + 8`) | — | 12 (`1 + 11`) | `LotArea` & `TotalBsmtSF` capped at train 99.5th pct |

*\*CSV-Reload Technical Note:* Structural absence is stored in-memory and in raw CSV as the literal string `"None"`. When reloaded via default `pandas.read_csv()` (`keep_default_na=True`), Pandas parses `"None"` back into `NaN` (`8,794` cells in `train_cleaned.csv`, `8,922` in `test_cleaned.csv`). Use `keep_default_na=False` to preserve literal `"None"` tokens (verified `0` empty cells), or re-apply `.fillna("None")` in downstream pipelines (Module 4 already handles this explicitly for ordinal columns).

---

## 2. Detailed Cleaning Steps

### 2.1 Duplicate Audit
* **Exact rows, duplicate `Id`s, and feature-level duplicates:** `0` found in both `train` and `test`.

### 2.2 Categorical Standardization (`4,233` train / `4,215` test cells)

| Column | Rule / Standardization | Train Modified | Test Modified |
| :--- | :--- | ---: | ---: |
| `Exterior1st` | Harmonize siding codes across `Exterior1st` / `Exterior2nd` | 206 | 205 |
| `Exterior2nd` | Fix Ames typos (`Brk Cmn`→`BrkComm`, `CmentBd`→`CemntBd`, `Wd Shng`→`WdShing`) | 302 | 318 |
| `MSZoning` | Remove parenthetical suffix (`C (all)` → `C`) | 10 | 15 |
| `BldgType` | Expand dwelling codes to readable canonical labels (`1Fam`→`SingleFamily`, `2fmCon`→`TwoFamilyConversion`, `Duplex`→`Duplex`, `Twnhs`→`TownhouseInside`, `TwnhsE`→`TownhouseEnd`) — no classes merged | 1,460 | 1,459 |
| `HouseStyle` | Standardize story-style naming (`1.5Fin`→`1.5StoryFin`, `SFoyer`→`SplitFoyer`, `SLvl`→`SplitLevel`, etc.) | 1,460 | 1,459 |
| `renovation_type` | Normalize underscore formatting (`Kitchen_Bath`→`KitchenBath`, `Major_Structural`→`MajorStructural`) | 795 | 759 |

### 2.3 Deterministic Logic & Data-Entry Error Fixes

| Check | Train Fixed | Test Fixed | Details |
| :--- | ---: | ---: | :--- |
| `GarageYrBlt > 2010` | 0 | 1 | Typo `2207` → `2007` (`Id 2593`) |
| Temporal logic (`YearRemodAdd < YearBuilt`, `YrSold < YearBuilt`, `YearRemodAdd > YrSold`) | 1 | 4 | Train: `Id 524` (`YearRemodAdd=2008 > YrSold=2007`, also removed as outlier below). Test: `1`× `YearRemodAdd < YearBuilt`, `1`× `YrSold < YearBuilt` (`Id 2550`), `2`× `YearRemodAdd > YrSold` (`Id 2296`, `Id 2550`) |
| `MasVnrType` non-null when `MasVnrArea == 0` | 2 | 1 | Set to structural `"None"` |
| Phantom detached garage (`GarageType` set, area/cars/yr all `NaN`) | 0 | 1 | Set `GarageType` to structural `"None"` (`Id 2577`) |

Post-cleaning assertions confirm `0` remaining temporal inversions and `0` impossible garage years in both splits.

### 2.4 Missing Value Treatment (Leakage-Free Imputation)
1. **Context-aware partial repairs:** Populate missing `PoolQC`, `MasVnrType`, basement, and garage attributes using training modes (or `YearBuilt` for missing `GarageYrBlt` when a garage exists).
2. **Structural absence encoding:**
   * Categorical (`PoolQC`, `MiscFeature`, `Alley`, `Fence`, `MasVnrType`, `FireplaceQu`, garage/basement categoricals, `renovation_type`, `renovation_contractor`) → `"None"`.
   * `renovation_permit_id` → `"NoPermit"`.
   * Numeric (`MasVnrArea`, basement SF/baths, `GarageCars`, `GarageArea`, `GarageYrBlt`) → `0.0`.
   * *Modeling Note (`GarageYrBlt = 0.0`):* Used as a structural sentinel for the `81` training homes without a garage; tree models handle this cleanly, while linear/scaled models in Module 4 must account for it (e.g., via garage presence flags / age derivation).
3. **Statistical imputation (fit on train only):**
   * `LotFrontage`: `Neighborhood`-stratified median (global median fallback).
   * Remaining categorical columns (`Electrical`, `MSZoning`, `Functional`, `Utilities`, `Exterior1st`, `Exterior2nd`, `KitchenQual`, `SaleType`): training mode.
   * Remaining numeric columns: training median.

---

## 3. Outlier Treatment & Skewness Reduction

### 3.1 Removal of Extreme Leverage Outliers (Train Only)
* **Criterion:** `GrLivArea > 4,000` sq ft AND `SalePrice < $300,000`.
* **Removed:** `Id 524` (`Edwards`, `4,676` sq ft, `$184,750`, `Partial`) and `Id 1299` (`Edwards`, `5,642` sq ft, `$160,000`, `Partial`). Valid luxury estates (`Id 692`, `Id 1183` in `NoRidge`) are retained.
* **Impact:** `GrLivArea` max dropped from `5,642` to `4,476` sq ft; skewness dropped from `1.367` to `1.011` (**`-26.0%`**).

### 3.2 Winsorization (Training-Set 99.5th Percentile, Post-Outlier-Removal Base `n = 1,458`)

| Feature | Upper Cap (99.5th Pct) | Train Capped | Test Capped | Train Max (Before → After) | Train Skew (Before → After) | Test Max (Before → After) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LotArea` | `53,192.80` | 8 | 1 | `215,245` → `53,192.80` | `12.574` → `3.814` | `56,600` → `53,192.80` |
| `TotalBsmtSF` | `2,374.33` | 8 | 11 | `3,206` → `2,374.33` | `0.512` → `0.307` | `5,095` → `2,374.33` |

*(Note: Both before/after comparisons above consistently use the `n = 1,458` post-leverage-removal training base; raw pre-removal `LotArea` skewness on `n = 1,460` was `12.208`, and raw `TotalBsmtSF` max was `6,110` sq ft due to `Id 1299`.)*

---

## 4. Quality Assurance & Downstream Verification
* Saved artifacts: `data/processed/train_cleaned.csv` (`1,458 × 94`), `data/processed/test_cleaned.csv` (`1,459 × 93`), and 3 before/after diagnostic plots in `figures/`.
* Module 1 data integrity verified post-cleaning: `25` unique `Faker` contractors preserved in `train_cleaned.csv` and `corr(amenity_composite_score, SalePrice) = +0.1456`.
