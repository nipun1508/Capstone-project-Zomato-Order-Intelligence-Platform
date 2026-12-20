"""Shared, leakage-aware feature construction for ETA and later model stages."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"

NUMERIC_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "restaurant_frequency",
    "hour",
    "hour_sin",
    "hour_cos",
    "distance_rain_km",
    "restaurant_rating",
    "restaurant_avg_prep_min",
)

CATEGORICAL_FEATURES = (
    "city",
    "weather",
    "payment_mode",
    "peak_period",
    "distance_band",
    "restaurant_cuisine",
    "restaurant_price_tier",
)

ETA_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def _restaurant_catalog() -> pd.DataFrame:
    if not RESTAURANTS_PATH.is_file():
        raise FileNotFoundError(
            f"Restaurant reference data is required: {RESTAURANTS_PATH}"
        )
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(
    df: pd.DataFrame,
    freq_counts: dict[int, int],
    reject_leakage: bool = False,
) -> pd.DataFrame:
    """Build ETA predictors using a fixed training frequency map.

    The restaurant frequency dictionary is supplied by the caller and is not
    recomputed from validation, test, or prediction-request rows.
    """
    if reject_leakage:
        leaked = {"delivery_time_min", "cancelled", "refund_issued"}.intersection(
            df.columns
        )
        if leaked:
            raise ValueError(f"Target leakage columns are not allowed: {sorted(leaked)}")

    required = {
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
    }
    absent = required.difference(df.columns)
    if absent:
        raise ValueError(f"Order frame is missing required columns: {sorted(absent)}")

    features = df.copy()
    if is_datetime64_any_dtype(features["order_ts"]):
        order_ts = features["order_ts"]
    else:
        order_ts = pd.to_datetime(features["order_ts"], format="mixed", errors="raise")
    hour = order_ts.dt.hour.astype("int16")

    features = features.merge(
        _restaurant_catalog(),
        how="left",
        on="restaurant_id",
        validate="many_to_one",
        indicator="_restaurant_match",
    )
    if not features["_restaurant_match"].eq("both").all():
        unmatched = int(features["_restaurant_match"].eq("left_only").sum())
        raise ValueError(f"{unmatched} orders have no matching restaurant.")

    features["restaurant_frequency"] = (
        features["restaurant_id"].map(freq_counts).fillna(0).astype("float64")
    )
    features["hour"] = hour.to_numpy()
    features["peak_period"] = np.where(
        features["hour"].between(19, 21, inclusive="both"), "peak", "off_peak"
    )
    features["hour_sin"] = np.sin(2.0 * np.pi * features["hour"] / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * features["hour"] / 24.0)
    adverse_weather = features["weather"].isin(("rain", "heavy_rain")).astype(float)
    features["distance_rain_km"] = features["distance_km"] * adverse_weather
    features["distance_band"] = pd.cut(
        features["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    )

    features["restaurant_cuisine"] = features["cuisine"]
    features["restaurant_rating"] = features["rating"]
    features["restaurant_avg_prep_min"] = features["avg_prep_min"]
    features["restaurant_price_tier"] = features["price_tier"].astype("string")

    result = features.loc[:, ETA_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype("object")
        result[column] = result[column].where(result[column].notna(), np.nan)
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result
