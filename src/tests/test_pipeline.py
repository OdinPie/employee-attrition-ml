"""Unit Tests for Data Pipeline: data loading, preprocessing, model building"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import load_data
from preprocessing import build_preprocessor
from models import get_model


class TestDataLoader(unittest.TestCase):
    """Test data loading and validation."""

    def test_data_loads(self):
        """Test that data loads successfully."""
        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 1000)

    def test_attrition_column_exists(self):
        """Test that Attrition column exists and is last."""
        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        self.assertIn('Attrition', df.columns)
        self.assertEqual(df.columns[-1], 'Attrition')

    def test_constant_columns_removed(self):
        """Test that constant columns are removed."""
        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        self.assertNotIn('EmployeeCount', df.columns)
        self.assertNotIn('Over18', df.columns)
        self.assertNotIn('StandardHours', df.columns)

    def test_no_null_values(self):
        """Test that data has no null values."""
        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        self.assertEqual(df.isnull().sum().sum(), 0)


class TestPreprocessor(unittest.TestCase):
    """Test preprocessing pipeline."""

    def setUp(self):
        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        self.X = df.drop("Attrition", axis=1)
        self.preprocessor = build_preprocessor(self.X)

    def test_preprocessor_fits(self):
        """Test that preprocessor fits without errors."""
        X_transformed = self.preprocessor.fit_transform(self.X)
        self.assertIsNotNone(X_transformed)
        self.assertEqual(X_transformed.shape[0], len(self.X))

    def test_no_nan_in_output(self):
        """Test that preprocessed output has no NaN values."""
        X_transformed = self.preprocessor.fit_transform(self.X)
        self.assertEqual(np.isnan(X_transformed).sum(), 0)

    def test_feature_names_available(self):
        """Test that feature names can be extracted from preprocessor."""
        self.preprocessor.fit(self.X)
        feature_names = self.preprocessor.get_feature_names_out()
        self.assertGreater(len(feature_names), 0)


class TestModel(unittest.TestCase):
    """Test model building and fitting."""

    def test_models_build(self):
        """Test that all model types can be instantiated."""
        configs = {
            "logistic": {"type": "logistic", "class_weight": "balanced", "max_iter": 1000},
            "random_forest": {"type": "random_forest", "n_estimators": 100},
            "svm": {"type": "svm"}
        }

        for model_type, model_config in configs.items():
            config = {"model": model_config, "seed": 42}
            model = get_model(config)
            self.assertIsNotNone(model)
            self.assertTrue(hasattr(model, 'fit'))
            self.assertTrue(hasattr(model, 'predict'))


class TestDataLeakagePrevention(unittest.TestCase):
    """Test that Pipeline prevents data leakage in cross-validation."""

    def test_pipeline_pattern(self):
        """Test that Pipeline pattern is used for proper CV isolation."""
        from sklearn.pipeline import Pipeline as SklearnPipeline
        from sklearn.model_selection import train_test_split

        df = load_data("data/raw/10-HR-Employee-Attrition.csv")
        x_df = df.drop("Attrition", axis=1)
        y = (df["Attrition"] == "Yes").astype(int).values

        preprocessor = build_preprocessor(x_df)
        config = {"model": {"type": "svm", "class_weight": "balanced", "max_iter": 1000}, "seed": 42}
        model = get_model(config)

        pipeline = SklearnPipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        # Check that train-test split is on raw data BEFORE pipeline
        x_train, x_test, y_train, y_test = train_test_split(
            x_df, y, test_size=0.2, stratify=y, random_state=42
        )

        # Pipeline should fit on x_train (DataFrame) first
        pipeline.fit(x_train, y_train)

        # Predictions on x_test should work
        predictions = pipeline.predict(x_test)
        self.assertEqual(len(predictions), len(y_test))


if __name__ == '__main__':
    unittest.main()
