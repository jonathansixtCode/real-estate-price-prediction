"""
Module 4: Feature Engineering, Transformation & Selection
Ames Housing Dataset — Leak-Free Feature Pipeline

Provides modular functions for:
- Constructing domain-specific features without data leakage
- Applying log1p target/skew transforms, ordinal encoding, one-hot encoding, and scaling
- Reducing multicollinearity (correlation + VIF) and selecting top features
- Exporting processed CSV matrices directly to `data/processed`
"""

from typing import Dict, List, Tuple, Optional
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler


ORDINAL_QUALITY_MAP: Dict[str, int] = {
    "None": 0,
    "NA": 0,
    "Po": 1,
    "Fa": 2,
    "TA": 3,
    "Gd": 4,
    "Ex": 5,
}

BASEMENT_EXPOSURE_MAP: Dict[str, int] = {
    "None": 0,
    "NA": 0,
    "No": 1,
    "Mn": 2,
    "Av": 3,
    "Gd": 4,
}

BASEMENT_FINISH_MAP: Dict[str, int] = {
    "None": 0,
    "NA": 0,
    "Unf": 1,
    "LwQ": 2,
    "Rec": 3,
    "BLQ": 4,
    "ALQ": 5,
    "GLQ": 6,
}

GARAGE_FINISH_MAP: Dict[str, int] = {
    "None": 0,
    "NA": 0,
    "Unf": 1,
    "RFn": 2,
    "Fin": 3,
}


def _variance_inflation_factors(frame: pd.DataFrame) -> List[float]:
    values = frame.to_numpy(dtype=float)
    centered = values - values.mean(axis=0)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    constant = norms == 0
    normalized = np.divide(
        centered,
        norms,
        out=np.zeros_like(centered),
        where=norms != 0,
    )
    correlations = normalized.T @ normalized
    if np.any(constant):
        return [float("inf") if is_constant else 1.0 for is_constant in constant]
    rank = np.linalg.matrix_rank(correlations)
    if rank < correlations.shape[0]:
        for column_idx in range(correlations.shape[0] - 1, -1, -1):
            without_column = np.delete(
                np.delete(correlations, column_idx, axis=0),
                column_idx,
                axis=1,
            )
            if np.linalg.matrix_rank(without_column) == rank:
                return [
                    float("inf") if idx == column_idx else 1.0
                    for idx in range(correlations.shape[0])
                ]
    try:
        values = np.diag(np.linalg.inv(correlations)).tolist()
    except np.linalg.LinAlgError:
        return [float("inf") for _ in range(correlations.shape[0])]
    return [float(vif) for vif in values]


class LeakageSafeFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Fit target encoding and all learned feature transforms on one training fold."""

    def __init__(
        self,
        corr_threshold: float = 0.90,
        vif_threshold: float = 10.0,
        max_vif_cols: int = 80,
        top_k: int = 60,
        skew_threshold: float = 0.75,
        target_col: str = "SalePrice",
    ):
        self.corr_threshold = corr_threshold
        self.vif_threshold = vif_threshold
        self.max_vif_cols = max_vif_cols
        self.top_k = top_k
        self.skew_threshold = skew_threshold
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("LeakageSafeFeaturePreprocessor requires a pandas DataFrame.")
        if self.target_col in X.columns:
            raise ValueError(f"Target column '{self.target_col}' must not be included in X.")
        if y is None or len(y) != len(X):
            raise ValueError("A target value is required for every training row.")

        self.input_columns_ = [column for column in X.columns if column != "Id"]
        X = X.reindex(columns=self.input_columns_)
        y_values = np.asarray(y, dtype=float)
        sale_prices = np.expm1(y_values)
        area = (
            X["GrLivArea"].replace(0, np.nan).to_numpy(dtype=float) * 0.092903
            if "GrLivArea" in X.columns
            else np.full(len(X), np.nan)
        )
        price_per_sqm = sale_prices / area
        valid = np.isfinite(price_per_sqm)
        price_per_sqm = np.where(valid, price_per_sqm, np.nan)
        self.global_price_per_sqm_ = (
            float(np.nanmedian(price_per_sqm)) if valid.any() else 1296.0
        )

        neighborhoods = (
            X["Neighborhood"].to_numpy()
            if "Neighborhood" in X.columns
            else np.full(len(X), None, dtype=object)
        )
        self.neighborhood_price_per_sqm_ = {}
        self._training_price_per_sqm_loo = np.full(len(X), self.global_price_per_sqm_)
        neighborhood_series = pd.Series(neighborhoods)
        for neighborhood, row_indices in neighborhood_series.groupby(
            neighborhood_series, dropna=False
        ).groups.items():
            idx = np.asarray(list(row_indices), dtype=int)
            group_values = price_per_sqm[idx]
            group_values = group_values[np.isfinite(group_values)]
            if len(group_values):
                key = None if pd.isna(neighborhood) else neighborhood
                self.neighborhood_price_per_sqm_[key] = float(np.median(group_values))
            for row_idx in idx:
                remaining = price_per_sqm[idx[idx != row_idx]]
                remaining = remaining[np.isfinite(remaining)]
                if len(remaining):
                    self._training_price_per_sqm_loo[row_idx] = float(np.median(remaining))
                else:
                    global_remaining = np.delete(price_per_sqm, row_idx)
                    global_remaining = global_remaining[np.isfinite(global_remaining)]
                    self._training_price_per_sqm_loo[row_idx] = (
                        float(np.median(global_remaining))
                        if len(global_remaining)
                        else 1296.0
                    )

        derived = self._derive(X, self._training_price_per_sqm_loo)
        self._fit_feature_transforms(derived, y_values)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None, **fit_params):
        self.fit(X, y)
        return self._training_features_.copy()

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "selected_columns_"):
            raise ValueError("The preprocessor must be fitted before transform.")
        aligned = X.reindex(columns=self.input_columns_)
        encoded = self._derive(aligned, self._encoded_neighborhood_values(aligned))
        transformed = self._transform_features(encoded)
        return transformed.reindex(columns=self.selected_columns_, fill_value=0.0)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_columns_, dtype=object)

    def _encoded_neighborhood_values(self, X: pd.DataFrame) -> np.ndarray:
        if "Neighborhood" not in X.columns:
            return np.full(len(X), self.global_price_per_sqm_)
        return np.asarray([
            self.neighborhood_price_per_sqm_.get(
                None if pd.isna(value) else value,
                self.global_price_per_sqm_,
            )
            for value in X["Neighborhood"]
        ], dtype=float)

    def _derive(self, X: pd.DataFrame, encoded_target: np.ndarray) -> pd.DataFrame:
        derived, _ = construct_derived_features(X)
        derived["Neighborhood_Median_PricePerSqM"] = encoded_target
        return derived

    @staticmethod
    def _apply_ordinal_maps(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        qual_like_cols = [
            c for c in out.columns
            if any(token in c for token in [
                "Qual", "Cond", "Exter", "BsmtQual", "BsmtCond", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
            ])
            and out[c].dtype == "object"
        ]
        for col in qual_like_cols:
            out[col] = out[col].fillna("None").map(ORDINAL_QUALITY_MAP).fillna(0)
        if "BsmtExposure" in out.columns and out["BsmtExposure"].dtype == "object":
            out["BsmtExposure"] = out["BsmtExposure"].fillna("None").map(BASEMENT_EXPOSURE_MAP).fillna(0)
        for col in ["BsmtFinType1", "BsmtFinType2"]:
            if col in out.columns and out[col].dtype == "object":
                out[col] = out[col].fillna("None").map(BASEMENT_FINISH_MAP).fillna(0)
        if "GarageFinish" in out.columns and out["GarageFinish"].dtype == "object":
            out["GarageFinish"] = out["GarageFinish"].fillna("None").map(GARAGE_FINISH_MAP).fillna(0)
        return out

    def _fit_feature_transforms(self, frame: pd.DataFrame, y_values: np.ndarray) -> None:
        encoded = self._apply_ordinal_maps(frame)
        self.numeric_columns_ = encoded.select_dtypes(include=[np.number]).columns.tolist()
        self.numeric_medians_ = encoded[self.numeric_columns_].median().fillna(0.0)
        encoded[self.numeric_columns_] = encoded[self.numeric_columns_].fillna(self.numeric_medians_)
        self.skewed_columns_ = [
            col for col in self.numeric_columns_
            if encoded[col].min() >= 0 and abs(float(encoded[col].skew())) > self.skew_threshold
        ]
        encoded[self.skewed_columns_] = np.log1p(encoded[self.skewed_columns_])
        self.categorical_columns_ = [
            col for col in encoded.columns
            if (
                pd.api.types.is_object_dtype(encoded[col].dtype)
                or pd.api.types.is_string_dtype(encoded[col].dtype)
                or isinstance(encoded[col].dtype, pd.CategoricalDtype)
            )
        ]
        self.categorical_levels_ = {
            col: sorted(encoded[col].dropna().unique().tolist())
            for col in self.categorical_columns_
        }
        encoded = pd.get_dummies(encoded, columns=self.categorical_columns_, drop_first=True)
        self.encoded_columns_ = list(encoded.columns)
        encoded = encoded.fillna(0.0)
        self.scaler_ = RobustScaler()
        self.scaler_.fit(encoded)
        scaled = pd.DataFrame(
            self.scaler_.transform(encoded),
            columns=self.encoded_columns_,
            index=encoded.index,
        )
        self.selected_columns_ = self._select_columns(scaled, y_values)
        self._training_features_ = scaled.reindex(
            columns=self.selected_columns_, fill_value=0.0
        )

    def _transform_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        encoded = self._apply_ordinal_maps(frame)
        numeric_columns = [col for col in self.numeric_columns_ if col in encoded.columns]
        encoded[numeric_columns] = encoded[numeric_columns].fillna(
            self.numeric_medians_.reindex(numeric_columns)
        )
        for col in self.numeric_columns_:
            if col not in encoded.columns:
                encoded[col] = self.numeric_medians_.get(col, 0.0)
        encoded[self.skewed_columns_] = np.log1p(
            encoded[self.skewed_columns_].clip(lower=0)
        )
        for col in self.categorical_columns_:
            if col in encoded.columns:
                encoded[col] = pd.Categorical(
                    encoded[col], categories=self.categorical_levels_[col], ordered=True
                )
        encoded = pd.get_dummies(encoded, columns=self.categorical_columns_, drop_first=True)
        encoded = encoded.reindex(columns=self.encoded_columns_, fill_value=0.0)
        encoded = encoded.fillna(0.0)
        scaled = pd.DataFrame(
            self.scaler_.transform(encoded),
            columns=self.encoded_columns_,
            index=encoded.index,
        )
        return scaled

    def _select_columns(self, frame: pd.DataFrame, y_values: np.ndarray) -> List[str]:
        remaining = frame.copy()
        if remaining.shape[1] > 1:
            correlations = remaining.corr().abs()
            upper = correlations.where(
                np.triu(np.ones(correlations.shape), k=1).astype(bool)
            )
            drop_cols = [
                col for col in upper.columns
                if any(upper[col] > self.corr_threshold)
            ]
            remaining = remaining.drop(columns=drop_cols, errors="ignore")

        target = pd.Series(y_values, index=remaining.index)
        if remaining.shape[1] > 2:
            target_corr = remaining.apply(lambda col: abs(col.corr(target))).fillna(0.0)
            candidates = target_corr.nlargest(self.max_vif_cols).index.tolist()
            sub_frame = remaining[candidates].copy()
            while sub_frame.shape[1] > 1:
                vifs = _variance_inflation_factors(sub_frame)
                max_vif = max(vifs)
                if max_vif <= self.vif_threshold:
                    break
                drop_idx = int(np.argmax(vifs))
                column = sub_frame.columns[drop_idx]
                sub_frame = sub_frame.drop(columns=[column])
                remaining = remaining.drop(columns=[column], errors="ignore")

        scores = remaining.apply(lambda col: abs(col.corr(target))).fillna(0.0)
        return scores.nlargest(min(self.top_k, remaining.shape[1])).index.tolist()


def construct_derived_features(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    target_col: str = "SalePrice",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Create domain-engineered features without data leakage.
    Training rows use leave-one-out neighborhood prices; test rows use the full
    training-only neighborhood prices.
    """
    train_out = train_df.copy()
    test_out = test_df.copy() if test_df is not None else None

    if target_col in train_out.columns and "Neighborhood" in train_out.columns:
        gr_liv = train_out["GrLivArea"].replace(0, np.nan) if "GrLivArea" in train_out.columns else None
        if gr_liv is not None:
            sqm_area = gr_liv * 0.092903
            price_per_sqm = train_out[target_col] / sqm_area
            values = price_per_sqm.to_numpy(dtype=float)
            valid_values = values[np.isfinite(values)]
            global_median = float(np.median(valid_values)) if len(valid_values) else 1296.0
            nbhd_medians = price_per_sqm.groupby(train_out["Neighborhood"]).median()
            neighborhoods = train_out["Neighborhood"].to_numpy()
            train_encoding = np.full(len(train_out), global_median, dtype=float)
            group_positions = pd.Series(neighborhoods).groupby(
                pd.Series(neighborhoods), dropna=False
            ).groups
            for neighborhood, positions in group_positions.items():
                indices = np.asarray(list(positions), dtype=int)
                for position in indices:
                    group_remaining = values[indices[indices != position]]
                    group_remaining = group_remaining[np.isfinite(group_remaining)]
                    if len(group_remaining):
                        train_encoding[position] = float(np.median(group_remaining))
                    else:
                        global_remaining = np.delete(values, position)
                        global_remaining = global_remaining[np.isfinite(global_remaining)]
                        train_encoding[position] = (
                            float(np.median(global_remaining))
                            if len(global_remaining)
                            else 1296.0
                        )
        else:
            nbhd_medians = pd.Series(dtype=float)
            global_median = 1296.0
            train_encoding = np.full(len(train_out), global_median, dtype=float)
    else:
        nbhd_medians = pd.Series(dtype=float)
        global_median = 1296.0
        train_encoding = np.full(len(train_out), global_median, dtype=float)

    def _apply_domain_features(
        df: pd.DataFrame,
        target_encoding: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        out = df.copy()

        bsmt_sf = out["TotalBsmtSF"].fillna(0) if "TotalBsmtSF" in out.columns else 0
        gr_liv_sf = out["GrLivArea"].fillna(0) if "GrLivArea" in out.columns else 0
        out["TotalSF"] = gr_liv_sf + bsmt_sf
        out["GrLivArea_SqM"] = gr_liv_sf * 0.092903
        out["TotalSF_SqM"] = out["TotalSF"] * 0.092903

        if target_encoding is not None and "Neighborhood" in out.columns:
            out["Neighborhood_Median_PricePerSqM"] = target_encoding
        elif "Neighborhood" in out.columns and len(nbhd_medians) > 0:
            out["Neighborhood_Median_PricePerSqM"] = (
                out["Neighborhood"].map(nbhd_medians).fillna(global_median)
            )

        yr_sold = out["YrSold"] if "YrSold" in out.columns else 2010
        if "YearBuilt" in out.columns:
            out["PropertyAge"] = (yr_sold - out["YearBuilt"]).clip(lower=0)
            out["IsNewBuild"] = (out["PropertyAge"] <= 2).astype(int)
        if "YearRemodAdd" in out.columns:
            out["YearsSinceRemodel"] = (yr_sold - out["YearRemodAdd"]).clip(lower=0)
            out["IsRenovated"] = (
                (out["YearRemodAdd"] != out["YearBuilt"]).astype(int)
                if "YearBuilt" in out.columns
                else 0
            )
            if "YearBuilt" in out.columns:
                out["RemodelSpanYears"] = (out["YearRemodAdd"] - out["YearBuilt"]).clip(lower=0)
        if "GarageYrBlt" in out.columns:
            garage_yr = out["GarageYrBlt"].fillna(out["YearBuilt"] if "YearBuilt" in out.columns else yr_sold)
            out["GarageAge"] = (yr_sold - garage_yr).clip(lower=0)

        full_b = out["FullBath"].fillna(0) if "FullBath" in out.columns else 0
        half_b = out["HalfBath"].fillna(0) if "HalfBath" in out.columns else 0
        bsmt_full = out["BsmtFullBath"].fillna(0) if "BsmtFullBath" in out.columns else 0
        bsmt_half = out["BsmtHalfBath"].fillna(0) if "BsmtHalfBath" in out.columns else 0
        out["TotalBathrooms"] = full_b + 0.5 * half_b + bsmt_full + 0.5 * bsmt_half

        porch_cols = [
            c for c in ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
            if c in out.columns
        ]
        out["TotalPorchSF"] = out[porch_cols].fillna(0).sum(axis=1) if porch_cols else 0.0

        if "LotArea" in out.columns:
            lot_safe = out["LotArea"].replace(0, np.nan)
            out["LivingToLotRatio"] = (gr_liv_sf / lot_safe).fillna(0.0)

        amenity_cols = [c for c in ["Fireplaces", "GarageCars", "TotalBathrooms"] if c in out.columns]
        out["AmenityProximityScore"] = out[amenity_cols].fillna(0).sum(axis=1) if amenity_cols else 0.0

        if "OverallQual" in out.columns:
            out["Qual_x_TotalSF"] = out["OverallQual"].fillna(0) * out["TotalSF"]
            out["Qual_x_GrLivArea"] = out["OverallQual"].fillna(0) * gr_liv_sf

        return out

    train_engineered = _apply_domain_features(
        train_out,
        train_encoding if target_col in train_out.columns else None,
    )
    test_engineered = _apply_domain_features(test_out) if test_out is not None else None
    return train_engineered, test_engineered


def encode_and_transform_features(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    target_col: str = "SalePrice",
    skew_threshold: float = 0.75,
) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.DataFrame]]:
    """
    Transform target with log1p, encode ordinal and nominal features without leakage,
    unskew skewed numeric predictors, and scale with RobustScaler fit on train only.
    """
    train_work = train_df.copy()
    test_work = test_df.copy() if test_df is not None else None

    if target_col not in train_work.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")

    y_train_log = pd.Series(
        np.log1p(train_work[target_col].astype(float)),
        index=train_work.index,
        name=f"{target_col}_log",
    )

    drop_cols = [c for c in [target_col, "Id"] if c in train_work.columns]
    X_tr = train_work.drop(columns=drop_cols)
    X_te = test_work.drop(columns=[c for c in ["Id"] if c in test_work.columns]) if test_work is not None else None

    qual_like_cols = [
        c for c in X_tr.columns
        if any(token in c for token in ["Qual", "Cond", "Exter", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"])
        and X_tr[c].dtype == "object"
    ]
    for col in qual_like_cols:
        X_tr[col] = X_tr[col].fillna("None").map(ORDINAL_QUALITY_MAP).fillna(0)
        if X_te is not None and col in X_te.columns:
            X_te[col] = X_te[col].fillna("None").map(ORDINAL_QUALITY_MAP).fillna(0)

    if "BsmtExposure" in X_tr.columns and X_tr["BsmtExposure"].dtype == "object":
        X_tr["BsmtExposure"] = X_tr["BsmtExposure"].fillna("None").map(BASEMENT_EXPOSURE_MAP).fillna(0)
        if X_te is not None and "BsmtExposure" in X_te.columns:
            X_te["BsmtExposure"] = X_te["BsmtExposure"].fillna("None").map(BASEMENT_EXPOSURE_MAP).fillna(0)

    for bsmt_fin in ["BsmtFinType1", "BsmtFinType2"]:
        if bsmt_fin in X_tr.columns and X_tr[bsmt_fin].dtype == "object":
            X_tr[bsmt_fin] = X_tr[bsmt_fin].fillna("None").map(BASEMENT_FINISH_MAP).fillna(0)
            if X_te is not None and bsmt_fin in X_te.columns:
                X_te[bsmt_fin] = X_te[bsmt_fin].fillna("None").map(BASEMENT_FINISH_MAP).fillna(0)

    if "GarageFinish" in X_tr.columns and X_tr["GarageFinish"].dtype == "object":
        X_tr["GarageFinish"] = X_tr["GarageFinish"].fillna("None").map(GARAGE_FINISH_MAP).fillna(0)
        if X_te is not None and "GarageFinish" in X_te.columns:
            X_te["GarageFinish"] = X_te["GarageFinish"].fillna("None").map(GARAGE_FINISH_MAP).fillna(0)

    num_cols = X_tr.select_dtypes(include=[np.number]).columns.tolist()
    X_tr[num_cols] = X_tr[num_cols].fillna(X_tr[num_cols].median())
    if X_te is not None:
        te_num_cols = [c for c in num_cols if c in X_te.columns]
        X_te[te_num_cols] = X_te[te_num_cols].fillna(X_tr[te_num_cols].median())

    skewed_cols = [
        c for c in num_cols
        if X_tr[c].min() >= 0 and abs(float(X_tr[c].skew())) > skew_threshold
    ]
    for col in skewed_cols:
        X_tr[col] = np.log1p(X_tr[col])
        if X_te is not None and col in X_te.columns:
            X_te[col] = np.log1p(X_te[col].clip(lower=0))

    cat_cols = X_tr.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X_tr = pd.get_dummies(X_tr, columns=cat_cols, drop_first=True)
        if X_te is not None:
            te_cat_cols = [c for c in cat_cols if c in X_te.columns]
            X_te = pd.get_dummies(X_te, columns=te_cat_cols, drop_first=True)
            X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)

    scaler = RobustScaler()
    scale_cols = X_tr.select_dtypes(include=[np.number]).columns.tolist()
    if scale_cols:
        X_tr[scale_cols] = scaler.fit_transform(X_tr[scale_cols])
        if X_te is not None:
            X_te[scale_cols] = scaler.transform(X_te[scale_cols])

    X_tr = X_tr.fillna(0.0)
    if X_te is not None:
        X_te = X_te.fillna(0.0)

    return X_tr, y_train_log, X_te


def select_features_pipeline(
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    X_test: Optional[pd.DataFrame] = None,
    corr_threshold: float = 0.90,
    vif_threshold: float = 10.0,
    max_vif_cols: int = 80,
    top_k: int = 60,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """
    Prune extreme collinearity (|r| > corr_threshold and iterative VIF > vif_threshold)
    and select top_k features via target correlation rank.
    """
    X_tr = X_train.copy()
    X_te = X_test.copy() if X_test is not None else None

    if X_tr.shape[1] > 1:
        corr_matrix = X_tr.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr_cols = [col for col in upper.columns if any(upper[col] > corr_threshold)]
        X_tr = X_tr.drop(columns=high_corr_cols, errors="ignore")

    if X_tr.shape[1] > 2:
        target_corr_all = X_tr.apply(lambda s: abs(s.corr(y_train_log))).fillna(0.0)
        vif_candidates = target_corr_all.sort_values(ascending=False).head(max_vif_cols).index.tolist()
        if len(vif_candidates) >= 2:
            sub_df = X_tr[vif_candidates].copy()
            while sub_df.shape[1] > 1:
                vifs = _variance_inflation_factors(sub_df)
                max_vif = max(vifs)
                if max_vif > vif_threshold:
                    drop_idx = int(np.argmax(vifs))
                    col_to_drop = sub_df.columns[drop_idx]
                    sub_df = sub_df.drop(columns=[col_to_drop])
                    X_tr = X_tr.drop(columns=[col_to_drop], errors="ignore")
                else:
                    break

    scores = X_tr.apply(lambda s: abs(s.corr(y_train_log))).fillna(0.0)
    selected_cols = scores.sort_values(ascending=False).head(min(top_k, X_tr.shape[1])).index.tolist()

    X_tr_selected = X_tr[selected_cols].copy()
    X_te_selected = None
    if X_te is not None:
        X_te_selected = X_te.reindex(columns=selected_cols, fill_value=0.0).copy()

    return X_tr_selected, X_te_selected, selected_cols


def save_processed_datasets(
    X_train_selected: pd.DataFrame,
    y_train_log: pd.Series,
    X_test_selected: Optional[pd.DataFrame] = None,
    output_dir: str = os.path.join("data", "processed"),
) -> Dict[str, str]:
    """
    Save engineered feature matrices and log-transformed target to CSV files
    directly inside the relative path `data/processed`.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths: Dict[str, str] = {}

    x_tr_path = os.path.join(output_dir, "X_train_selected.csv")
    y_tr_path = os.path.join(output_dir, "y_train_log.csv")
    X_train_selected.to_csv(x_tr_path, index=False)
    y_train_log.to_csv(y_tr_path, index=False)
    saved_paths["X_train_selected"] = x_tr_path
    saved_paths["y_train_log"] = y_tr_path

    if X_test_selected is not None:
        x_te_path = os.path.join(output_dir, "X_test_selected.csv")
        X_test_selected.to_csv(x_te_path, index=False)
        saved_paths["X_test_selected"] = x_te_path

    return saved_paths


def run_feature_engineering_pipeline(
    data_dir: str = os.path.join("data", "processed"),
    raw_dir: str = os.path.join("data", "raw"),
    target_col: str = "SalePrice",
    top_k: int = 60,
) -> Dict[str, str]:
    """
    End-to-end execution helper: loads cleaned data from `data/processed`
    (with fallback to `data/raw`), runs feature engineering & selection,
    and saves `X_train_selected.csv`, `y_train_log.csv`, and `X_test_selected.csv`
    directly into `data/processed`.
    """
    train_path = os.path.join(data_dir, "train_cleaned.csv")
    test_path = os.path.join(data_dir, "test_cleaned.csv")

    if not os.path.exists(train_path):
        train_path = os.path.join(raw_dir, "train.csv")
        test_path = os.path.join(raw_dir, "test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Neither {os.path.join(data_dir, 'train_cleaned.csv')} nor "
            f"{os.path.join(raw_dir, 'train.csv')} was found."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None

    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")
    y_tr_log = pd.Series(
        np.log1p(train_df[target_col].astype(float)),
        index=train_df.index,
        name=f"{target_col}_log",
    )
    X_tr = train_df.drop(columns=[target_col, "Id"], errors="ignore")
    X_te = test_df.drop(columns=["Id"], errors="ignore") if test_df is not None else None
    preprocessor = LeakageSafeFeaturePreprocessor(top_k=top_k)
    X_tr_sel = preprocessor.fit_transform(X_tr, y_tr_log)
    X_te_sel = preprocessor.transform(X_te) if X_te is not None else None

    return save_processed_datasets(
        X_train_selected=X_tr_sel,
        y_train_log=y_tr_log,
        X_test_selected=X_te_sel,
        output_dir=data_dir,
    )


if __name__ == "__main__":
    saved = run_feature_engineering_pipeline()
    for name, path in saved.items():
        print(f"Saved {name}: {path}")