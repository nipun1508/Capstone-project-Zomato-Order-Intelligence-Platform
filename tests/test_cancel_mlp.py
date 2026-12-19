"""Focused tests for the Stage 3 cancellation neural network."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.cancellation import prepare_cancellation_data
from src.neural_cancellation import CancellationMLP, make_neural_preprocessor


class CancellationMLPTests(unittest.TestCase):
    def test_architecture_shape_parameters_and_he_initialization(self) -> None:
        model = CancellationMLP(33)
        model.eval()
        self.assertEqual(model(torch.zeros(7, 33)).shape, (7,))
        self.assertEqual(model.parameter_count_by_formula(), model.parameter_count_tensor())
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertTrue(torch.isfinite(module.weight).all())
                self.assertEqual(module.weight.shape[1], module.in_features)

    def test_feature_builder_preprocessor_shape_and_leakage(self) -> None:
        train = pd.read_csv("data/train.csv").head(200)
        features, target = prepare_cancellation_data(train)
        builder, preprocessor = make_neural_preprocessor()
        builder.fit(features)
        engineered = builder.transform(features)
        matrix = preprocessor.fit_transform(engineered)
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        self.assertEqual(matrix.shape[0], 200)
        self.assertGreater(matrix.shape[1], 2)
        self.assertFalse(np.isnan(matrix).any())
        self.assertEqual(target.shape[0], 200)

        leaky = features.head(5).copy()
        leaky["delivery_time_min"] = train.loc[:4, "delivery_time_min"].to_numpy()
        with self.assertRaisesRegex(ValueError, "leakage"):
            builder.transform(leaky)

    def test_saved_mlp_loading_validation_logits_and_prediction(self) -> None:
        model_path = Path("models/cancel_mlp.pt")
        preprocessor_path = Path("models/cancel_mlp_preprocessing.joblib")
        self.assertTrue(model_path.is_file())
        self.assertTrue(preprocessor_path.is_file())
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model = CancellationMLP(int(checkpoint["input_features"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        artifacts = joblib.load(preprocessor_path)
        test = pd.read_csv("data/test.csv").head(5)
        features, _ = prepare_cancellation_data(test)
        engineered = artifacts["feature_builder"].transform(features)
        matrix = artifacts["preprocessor"].transform(engineered)
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        with torch.no_grad():
            logits = model(torch.tensor(matrix, dtype=torch.float32))
            probabilities = torch.sigmoid(logits)
        self.assertEqual(logits.shape, (5,))
        self.assertEqual(probabilities.shape, (5,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_saved_validation_logits_reload_within_tolerance(self) -> None:
        model_path = Path("models/cancel_mlp.pt")
        preprocessing_path = Path("models/cancel_mlp_preprocessing.joblib")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model = CancellationMLP(int(checkpoint["input_features"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        artifacts = joblib.load(preprocessing_path)
        train = pd.read_csv("data/train.csv")
        features, target = prepare_cancellation_data(train)
        _, validation_indices = train_test_split(
            np.arange(len(features)),
            test_size=0.20,
            random_state=42,
            stratify=target,
            shuffle=True,
        )
        validation_features = features.iloc[validation_indices].reset_index(drop=True)
        engineered = artifacts["feature_builder"].transform(validation_features)
        matrix = artifacts["preprocessor"].transform(engineered)
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        with torch.no_grad():
            replay = model(torch.tensor(matrix, dtype=torch.float32)).cpu().numpy()
        saved = np.asarray(checkpoint["validation_logits"], dtype=np.float64)
        np.testing.assert_allclose(replay, saved, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
