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
