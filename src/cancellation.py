"""Leakage-safe feature and pipeline helpers for cancellation-risk models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    ETA_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)

CANCELLATION_TARGET = "cancelled"
LEAKAGE_COLUMNS = ("delivery_time_min", "refund_issued")
IDENTIFIER_COLUMNS = ("order_id", "customer_id")
CANCELLATION_SOURCE_COLUMNS = (
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
)


def _validate_predictors(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Cancellation predictors must be a pandas DataFrame.")
    leaked = sorted(set(LEAKAGE_COLUMNS).intersection(frame.columns))
    if leaked:
        raise ValueError(f"Target leakage columns are not allowed: {leaked}")
    absent = sorted(set(CANCELLATION_SOURCE_COLUMNS).difference(frame.columns))
    if absent:
        raise ValueError(f"Cancellation predictors are missing columns: {absent}")


def prepare_cancellation_data(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return only order-time predictors and the binary cancellation target."""
    if CANCELLATION_TARGET not in frame:
        raise ValueError(f"Missing cancellation target: {CANCELLATION_TARGET}")
    target = frame[CANCELLATION_TARGET]
    if target.isna().any() or not target.isin((0, 1)).all():
        raise ValueError("Cancellation target must contain only non-missing 0/1 values.")
    absent = sorted(set(CANCELLATION_SOURCE_COLUMNS).difference(frame.columns))
    if absent:
        raise ValueError(f"Cancellation data are missing columns: {absent}")
    predictors = frame.loc[:, CANCELLATION_SOURCE_COLUMNS].copy()
    _validate_predictors(predictors)
    return predictors, target.astype("int8").rename(CANCELLATION_TARGET)


def restaurant_frequency_counts(frame: pd.DataFrame) -> dict[int, int]:
    """Count restaurants from only the rows supplied by the fitting split."""
    _validate_predictors(frame)
    return {
        int(restaurant_id): int(count)
        for restaurant_id, count in frame["restaurant_id"].value_counts().items()
    }


class TrainingFrequencyFeatureBuilder(BaseEstimator, TransformerMixin):
    """Fit restaurant counts from each pipeline's training rows only."""

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> TrainingFrequencyFeatureBuilder:
        _validate_predictors(X)
        self.freq_counts_ = {
            int(restaurant_id): int(count)
            for restaurant_id, count in X["restaurant_id"].value_counts().items()
        }
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _validate_predictors(X)
        if not hasattr(self, "freq_counts_"):
            raise RuntimeError("Feature builder must be fitted before transform.")
        return build_features(X, self.freq_counts_)

    def get_feature_names_out(
        self, input_features: Any = None
    ) -> np.ndarray:
        return np.asarray(ETA_FEATURES, dtype=object)


def _make_preprocessor() -> ColumnTransformer:
    numeric = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def make_cancellation_pipeline(
    classifier: Any,
    sampler: Any = None,
    *,
    freq_counts: dict[int, int],
) -> Pipeline:
    """Build a pipeline embedding the fitting split's restaurant frequencies."""
    return Pipeline(
        steps=[
            (
                "feature_builder",
                FunctionTransformer(
                    build_features,
                    kw_args={
                        "freq_counts": dict(freq_counts),
                        "reject_leakage": True,
                    },
                ),
            ),
            ("preprocessor", _make_preprocessor()),
            ("sampler", sampler if sampler is not None else "passthrough"),
            ("classifier", classifier),
        ]
    )
