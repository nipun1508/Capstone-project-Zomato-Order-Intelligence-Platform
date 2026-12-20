"""Focused tests for leakage-safe cancellation-risk inputs and pipelines."""

from __future__ import annotations

import unittest
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer

from src.cancellation import (
    LEAKAGE_COLUMNS,
    TrainingFrequencyFeatureBuilder,
    make_cancellation_pipeline,
    prepare_cancellation_data,
    restaurant_frequency_counts,
)
from src.features import build_features


class CancellationDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.training = pd.read_csv("data/train.csv")

    def test_prepare_data_excludes_target_leakage_and_identifiers(self) -> None:
        features, target = prepare_cancellation_data(self.training)

        self.assertEqual(len(features), len(self.training))
        self.assertEqual(len(target), len(self.training))
        self.assertEqual(set(target.unique()), {0, 1})
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(features.columns))
        self.assertTrue({"order_id", "customer_id"}.isdisjoint(features.columns))
        self.assertIn("restaurant_id", features.columns)

    def test_feature_builder_learns_restaurant_counts_from_fit_rows(self) -> None:
        features, _ = prepare_cancellation_data(self.training.head(80))
        fit_rows = features.iloc[:60]
        validation_rows = features.iloc[60:65]

        builder = TrainingFrequencyFeatureBuilder().fit(fit_rows)
        transformed = builder.transform(validation_rows)

        expected = fit_rows["restaurant_id"].value_counts().to_dict()
        self.assertEqual(builder.freq_counts_, expected)
        self.assertTrue(np.isfinite(transformed["restaurant_frequency"]).all())
        self.assertEqual(list(transformed.columns), list(builder.get_feature_names_out()))

    def test_pipeline_uses_shared_function_transformer_with_fit_counts(self) -> None:
        features, target = prepare_cancellation_data(self.training.head(500))
        fit_rows = features.iloc[:400]
        fit_target = target.iloc[:400]
        expected_counts = restaurant_frequency_counts(fit_rows)
        pipeline = make_cancellation_pipeline(
            LogisticRegression(max_iter=1000),
            freq_counts=expected_counts,
        )
        step = pipeline.named_steps["feature_builder"]

        self.assertIsInstance(step, FunctionTransformer)
        self.assertIs(step.func, build_features)
        self.assertEqual(step.kw_args["freq_counts"], expected_counts)
        self.assertTrue(step.kw_args["reject_leakage"])

        pipeline.fit(fit_rows, fit_target)
        transformed = step.transform(features.iloc[400:405])
        self.assertTrue(np.isfinite(transformed["restaurant_frequency"]).all())

    def test_pipeline_predicts_and_rejects_leaky_features(self) -> None:
        features, target = prepare_cancellation_data(self.training.head(500))
        pipeline = make_cancellation_pipeline(
            LogisticRegression(max_iter=1000),
            sampler=SMOTE(random_state=42, k_neighbors=5),
            freq_counts=restaurant_frequency_counts(features),
        )
        pipeline.fit(features, target)

        probabilities = pipeline.predict_proba(features.head(5))[:, 1]
        self.assertEqual(probabilities.shape, (5,))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(hasattr(pipeline.named_steps["sampler"], "sampling_strategy_"))

        leaky = features.head(5).copy()
        leaky["delivery_time_min"] = self.training.loc[:4, "delivery_time_min"].to_numpy()
        with self.assertRaisesRegex(ValueError, "leakage"):
            pipeline.predict_proba(leaky)

    def test_saved_pipeline_reload_and_sample_predictions(self) -> None:
        model_path = Path("models/cancel_pipeline.joblib")
        threshold_path = Path("models/cancel_threshold.json")
        self.assertTrue(model_path.is_file())
        self.assertTrue(threshold_path.is_file())
        threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(threshold["threshold"], 0.05)
        self.assertLessEqual(threshold["threshold"], 0.95)

        test = pd.read_csv("data/test.csv")
        features, _ = prepare_cancellation_data(test)
        pipeline = joblib.load(model_path)
        step = pipeline.named_steps["feature_builder"]
        self.assertIsInstance(step, FunctionTransformer)
        self.assertIs(step.func, build_features)
        self.assertEqual(set(step.kw_args), {"freq_counts", "reject_leakage"})
        self.assertTrue(step.kw_args["reject_leakage"])
        predictions = pipeline.predict_proba(features.head(5))[:, 1]
        self.assertEqual(predictions.shape, (5,))
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()
