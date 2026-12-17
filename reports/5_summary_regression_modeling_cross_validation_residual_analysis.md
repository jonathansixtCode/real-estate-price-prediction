# Module 5: Fold-Safe Regression Evaluation & Residual Analysis

## Evaluation protocol

The 5-fold shuffled cross-validation (`random_state=42`) now starts from the raw augmented training predictors. Within each fold, data cleaning and all learned preprocessing are fit on that fold's training rows only: neighborhood price encoding (leave-one-out for training rows), imputation, category encoding, skew transforms, scaling, correlation/VIF pruning, and target-based feature selection. Validation rows are transformed using those fitted values; their targets are not used in feature construction or cleaning.

The final model fit and predictions for the separate 1,459-row test partition remain separate from cross-validation. The test data has no labels, so it supports prediction generation but not a test-set error estimate. CV RMSE and related metrics below are means of the individual fold metrics, not pooled OOF metrics.

## Available model results

Only four candidates were available in this environment. XGBoost and LightGBM could not be rerun because their packages are not installed; their previously published scores are pre-fix results and must not be compared as valid fold-safe scores.

| Rank | Model | RMSE log (mean ± SD) | R² log | RMSE USD | MAE USD | MAPE | R² USD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Ridge Regression (alpha=10) | 0.1460 ± 0.0191 | 0.8609 | $30,871.58 | $17,790.26 | 10.43% | 0.8191 |
| 2 | Lasso Regression (alpha=0.001) | 0.1464 ± 0.0198 | 0.8601 | $31,528.73 | $17,955.56 | 10.48% | 0.8113 |
| 3 | Linear Regression | 0.1472 ± 0.0195 | 0.8584 | $30,963.15 | $17,863.83 | 10.52% | 0.8154 |
| 4 | Random Forest | 0.1567 ± 0.0151 | 0.8419 | $32,285.22 | $19,335.50 | 11.03% | 0.8236 |

Ridge is the best of the models that could be rerun, with a mean fold RMSE of `0.1460` on the log scale. This is the fold-safe result; the former LightGBM CV score of `0.1167` is not a valid post-fix benchmark.

## Ridge out-of-fold residual diagnostics

The top available model's out-of-fold residuals (`actual - predicted`) have mean `-0.0011` and standard deviation `0.1470` on the log scale; the mean and median dollar residuals are `$1,104.23` and `$1,425.13`. The residual distribution is left-skewed (`-2.0197`) with kurtosis `16.0955`. Shapiro-Wilk gives `W=0.8786` and a displayed p-value of `0.0000`; 21 residuals exceed three standard deviations.

| Price segment | Mean dollar residual |
|---|---:|
| Q1: Budget (<$130k) | -$5,171.23 |
| Q2: Mid-Low | -$1,002.68 |
| Q3: Mid-High | -$3,227.08 |
| Q4: Luxury (>$214k) | $13,946.87 |

The largest absolute percentage error is an overprediction for an Edwards property (actual `$160,000`, predicted `$774,104`, 5,642 sq. ft.). It is retained as a validation observation: target-based outlier filtering is applied only to the training fold.

## Updated outputs

* `reports/figures/module5_model_comparison.png`
* `reports/figures/module5_residual_diagnostics.png`
* `submissions/module5_predictions.csv` (1,459 predictions; no missing values)

The original LightGBM/XGBoost scores and the former six-model comparisons remain unavailable for corrected evaluation in this environment.
