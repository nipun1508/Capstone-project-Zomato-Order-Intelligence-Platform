"""PyTorch architecture and preprocessing helpers for the cancellation neural challenger."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cancellation import (
    CANCELLATION_SOURCE_COLUMNS,
    TrainingFrequencyFeatureBuilder,
    prepare_cancellation_data,
)
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class CancellationMLP(torch.nn.Module):
    """A 64-32 hidden-layer binary cancellation classifier."""

    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.input_features = int(input_features)
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_features, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.BatchNorm1d(32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: torch.nn.Module) -> None:
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)

    def parameter_count_by_formula(self) -> int:
        d = self.input_features
        linear_and_bias = d * 64 + 64 + 64 * 32 + 32 + 32 * 1 + 1
        batch_norm = 64 * 2 + 32 * 2
        return linear_and_bias + batch_norm

    def parameter_count_tensor(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def make_neural_preprocessor() -> tuple[TrainingFrequencyFeatureBuilder, ColumnTransformer]:
    """Create training-fitted frequency and dense-tabular preprocessing objects."""
    numeric = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    return TrainingFrequencyFeatureBuilder(), preprocessor


def transform_neural_features(
    frame: pd.DataFrame,
    feature_builder: TrainingFrequencyFeatureBuilder,
    preprocessor: ColumnTransformer,
) -> np.ndarray:
    """Reject leakage, build shared features, then transform for the PyTorch input."""
    predictors, _ = prepare_cancellation_data(frame)
    engineered = feature_builder.transform(predictors)
    matrix = preprocessor.transform(engineered)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)
