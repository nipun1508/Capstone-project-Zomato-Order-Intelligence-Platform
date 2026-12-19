"""Cleaning, splitting, outlier flagging, and imputation for order data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

MISSING_COUNT_COLUMNS = ("distance_km", "prep_time_min", "rider_load", "weather")
VALID_CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")


def _missing_cell_count(df: pd.DataFrame) -> int:
    return int(df.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum())


def _record_cleaning_step(
    log: list[dict[str, Any]], step: str, df: pd.DataFrame
) -> None:
    log.append(
        {
            "step": step,
            "rows": len(df),
            "missing_cells": _missing_cell_count(df),
        }
    )


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the four assessment cleaning steps in their required order."""
    required = {
        "order_ts",
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Orders are missing required columns: {sorted(missing_columns)}")

    cleaned = df.copy()
    log: list[dict[str, Any]] = []

    cleaned = cleaned.drop_duplicates(keep="first").copy()
    _record_cleaning_step(log, "1. Remove exact duplicate rows", cleaned)

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    cleaned["city"] = cleaned["city"].astype("string").str.title()
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})
    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    _record_cleaning_step(log, "2. Standardise strings and missing weather", cleaned)

    values = (
        cleaned["order_value_inr"]
        .astype("string")
        .str.replace(r"^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )
    cleaned["order_value_inr"] = pd.to_numeric(values, errors="raise")

    timestamp_text = cleaned["order_ts"].astype("string")
    year_first = timestamp_text.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False
    )
    day_first = timestamp_text.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False
    )
    unrecognised = timestamp_text.notna() & ~(year_first | day_first)
    if unrecognised.any():
        examples = timestamp_text.loc[unrecognised].head(5).tolist()
        raise ValueError(f"Unrecognised order_ts values: {examples}")

    parsed_timestamps = pd.Series(
        pd.NaT, index=cleaned.index, dtype="datetime64[ns]"
    )
    parsed_timestamps.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )
    parsed_timestamps.loc[day_first] = pd.to_datetime(
        timestamp_text.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )
    cleaned["order_ts"] = parsed_timestamps
    _record_cleaning_step(log, "3. Correct numeric and timestamp types", cleaned)

    impossible = cleaned["items"].eq(0) | cleaned["distance_km"].lt(0)
    cleaned = cleaned.loc[~impossible].copy().reset_index(drop=True)
    _record_cleaning_step(log, "4. Remove impossible item and distance values", cleaned)

    cleaned.attrs["cleaning_log"] = log
    return cleaned


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Raise an AssertionError when any required cleaned-data invariant fails."""
    assert not df.duplicated().any(), "Cleaned orders contain duplicate rows."
    assert set(df["city"].dropna().unique()) == set(VALID_CITIES), (
        "Cleaned orders must contain exactly the five valid cities."
    )
    assert df["items"].ge(1).all(), "Every cleaned order must have at least one item."
    assert df.loc[df["distance_km"].notna(), "distance_km"].gt(0).all(), (
        "Present distance values must be positive."
    )
    assert is_datetime64_any_dtype(df["order_ts"]), (
        "order_ts must be parsed as a datetime column."
    )
    assert df["order_ts"].notna().all(), "Every order timestamp must parse."
    lower = pd.Timestamp("2026-01-01 00:00")
    upper = pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lower, upper, inclusive="both").all(), (
        "Order timestamps fall outside the assessment date range."
    )
    assert is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr must have a numeric dtype."
    )


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add an IQR outlier flag, learning both fences from training values only."""
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_flagged = train.copy()
    test_flagged = test.copy()
    train_flagged["is_value_outlier"] = (
        train_flagged["order_value_inr"].lt(lower_fence)
        | train_flagged["order_value_inr"].gt(upper_fence)
    ).astype("int8")
    test_flagged["is_value_outlier"] = (
        test_flagged["order_value_inr"].lt(lower_fence)
        | test_flagged["order_value_inr"].gt(upper_fence)
    ).astype("int8")

    fences = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower_fence,
        "upper": upper_fence,
    }
    train_flagged.attrs["outlier_fences"] = fences
    test_flagged.attrs["outlier_fences"] = fences
    return train_flagged, test_flagged


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn numeric medians and weather mode on train, then apply to both sets."""
    numeric_columns = train.select_dtypes(include=[np.number]).columns.tolist()
    medians = train.loc[:, numeric_columns].median().to_dict()
    weather_mode = train["weather"].mode(dropna=True)
    if weather_mode.empty:
        raise ValueError("Cannot impute weather: training data has no observed values.")
    weather_value = weather_mode.iloc[0]

    train_imputed = train.copy()
    test_imputed = test.copy()
    train_imputed.loc[:, numeric_columns] = train_imputed.loc[
        :, numeric_columns
    ].fillna(medians)
    test_imputed.loc[:, numeric_columns] = test_imputed.loc[
        :, numeric_columns
    ].fillna(medians)
    train_imputed["weather"] = train_imputed["weather"].fillna(weather_value)
    test_imputed["weather"] = test_imputed["weather"].fillna(weather_value)

    if train_imputed.isna().to_numpy().any() or test_imputed.isna().to_numpy().any():
        missing = {
            "train": int(train_imputed.isna().to_numpy().sum()),
            "test": int(test_imputed.isna().to_numpy().sum()),
        }
        raise AssertionError(f"Imputation left missing values: {missing}")

    parameters: dict[str, Any] = {
        "numeric_medians": medians,
        "weather_mode": weather_value,
    }
    train_imputed.attrs["imputation_parameters"] = parameters
    test_imputed.attrs["imputation_parameters"] = parameters
    return train_imputed, test_imputed
