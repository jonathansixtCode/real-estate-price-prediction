import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import LeakageSafeFeaturePreprocessor


class LeakageSafeFeaturePreprocessorTests(unittest.TestCase):
    def test_validation_targets_do_not_change_target_derived_features(self):
        train = pd.DataFrame(
            {
                "Neighborhood": ["A", "A", "B", "B"],
                "GrLivArea": [100.0, 200.0, 100.0, 200.0],
                "OverallQual": [5, 6, 5, 6],
            }
        )
        train_y = np.log1p([100_000.0, 200_000.0, 120_000.0, 240_000.0])
        validation = pd.DataFrame(
            {
                "Neighborhood": ["A", "B"],
                "GrLivArea": [100.0, 100.0],
                "OverallQual": [5, 5],
            }
        )

        preprocessor = LeakageSafeFeaturePreprocessor(top_k=20)
        train_features = preprocessor.fit_transform(train, train_y)
        validation_features = preprocessor.transform(validation)
        altered_validation = validation.assign(SalePrice=[1.0, 1_000_000_000.0])
        altered_features = preprocessor.transform(altered_validation)
        encoded_column = preprocessor.encoded_columns_.index(
            "Neighborhood_Median_PricePerSqM"
        )
        expected_encoded = np.asarray([
            200_000.0 / (200.0 * 0.092903),
            240_000.0 / (200.0 * 0.092903),
        ])
        expected_training = np.asarray([
            200_000.0 / (200.0 * 0.092903),
            100_000.0 / (100.0 * 0.092903),
            240_000.0 / (200.0 * 0.092903),
            120_000.0 / (100.0 * 0.092903),
        ])

        np.testing.assert_allclose(
            validation_features["Neighborhood_Median_PricePerSqM"],
            altered_features["Neighborhood_Median_PricePerSqM"],
        )
        np.testing.assert_allclose(
            validation_features["Neighborhood_Median_PricePerSqM"],
            (expected_encoded - preprocessor.scaler_.center_[encoded_column])
            / preprocessor.scaler_.scale_[encoded_column],
        )
        np.testing.assert_allclose(
            train_features["Neighborhood_Median_PricePerSqM"],
            (expected_training - preprocessor.scaler_.center_[encoded_column])
            / preprocessor.scaler_.scale_[encoded_column],
        )

    def test_ordinal_mapping_preserves_nominal_condition_columns(self):
        df = pd.DataFrame({
            "Neighborhood": ["A", "A", "B", "B"],
            "GrLivArea": [1000.0, 1500.0, 1200.0, 1800.0],
            "OverallQual": [5, 6, 7, 8],
            "Condition1": ["Norm", "Feedr", "PosN", "Norm"],
            "Condition2": ["Norm", "Norm", "Artery", "Norm"],
            "SaleCondition": ["Normal", "Partial", "Abnorml", "Normal"],
            "KitchenQual": ["TA", "Gd", "Ex", "Fa"],
            "Functional": ["Typ", "Min1", "Typ", "Maj1"],
            "renovation_contractor": ["Foo LLC", "Bar Inc", "None", "Baz Co"],
            "renovation_permit_id": ["PRM-2001-1", "PRM-2002-2", "NoPermit", "PRM-2003-3"],
            "GarageYrBlt": [0.0, 1995.0, 0.0, 2005.0],
            "YrSold": [2008, 2008, 2009, 2010],
            "YearBuilt": [1990, 1995, 2000, 2005],
            "MSSubClass": [20, 60, 20, 120],
        })
        y = np.log1p([120_000.0, 180_000.0, 200_000.0, 280_000.0])

        preprocessor = LeakageSafeFeaturePreprocessor(top_k=60)
        preprocessor.fit_transform(df, y)

        # Metadata IDs must be excluded
        assert not any(c.startswith("renovation_permit_id") for c in preprocessor.encoded_columns_)
        assert not any(c.startswith("renovation_contractor") for c in preprocessor.encoded_columns_)

        # Nominal condition columns must be one-hot encoded (not collapsed to 0)
        assert any(c.startswith("Condition1_") for c in preprocessor.encoded_columns_)
        assert any(c.startswith("Condition2_") for c in preprocessor.encoded_columns_)
        assert any(c.startswith("SaleCondition_") for c in preprocessor.encoded_columns_)

        # MSSubClass must be one-hot encoded (not treated as numeric)
        assert any(c.startswith("MSSubClass_") for c in preprocessor.encoded_columns_)

        # True ordinal columns must remain single numeric columns
        assert "KitchenQual" in preprocessor.ordinal_columns_
        assert "Functional" in preprocessor.ordinal_columns_

    def test_garage_age_handles_zero_sentinel(self):
        from src.feature_engineering import construct_derived_features

        df = pd.DataFrame({
            "GarageYrBlt": [0.0, 2000.0, np.nan],
            "YrSold": [2010, 2010, 2010],
            "YearBuilt": [1990, 2000, 1985],
            "GrLivArea": [1500.0, 1600.0, 1400.0],
        })
        derived, _ = construct_derived_features(df)
        assert derived["HasGarage"].tolist() == [0, 1, 0]
        assert derived["GarageAge"].tolist() == [0.0, 10.0, 0.0]
        assert pd.isna(derived.loc[0, "GarageYrBlt"])

