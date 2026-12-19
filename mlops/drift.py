"""KS and PSI drift monitoring for Part E."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ("items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used")
WEATHER = ("clear", "rain", "heavy_rain", "missing")


def psi(reference: np.ndarray, actual: np.ndarray, edges: np.ndarray | None = None) -> tuple[float, int]:
    reference = reference[~pd.isna(reference)]
    actual = actual[~pd.isna(actual)]
    if edges is None:
        edges = np.quantile(reference, np.linspace(0, 1, 11))
        edges = np.unique(edges)
    edges = np.asarray(edges, dtype=float)
    if len(edges) <= 2:
        return 0.0, 1
    bins = np.digitize(actual, edges[1:-1], right=True)
    expected_bins = np.digitize(reference, edges[1:-1], right=True)
    counts_actual = np.bincount(bins, minlength=len(edges))
    counts_expected = np.bincount(expected_bins, minlength=len(edges))
    actual_share = (counts_actual + 1e-4) / (len(actual) + 1e-4 * len(counts_actual))
    expected_share = (counts_expected + 1e-4) / (len(reference) + 1e-4 * len(counts_expected))
    value = float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))
    return value, len(edges) - 1


def drift_level(value: float) -> str:
    if value < 0.1:
        return "no drift"
    if value <= 0.2:
        return "monitor"
    return "significant drift"


def weather_psi(reference: pd.Series, actual: pd.Series) -> float:
    def shares(frame: pd.Series) -> np.ndarray:
        values = frame.astype("object").where(frame.notna(), "missing")
        counts = values.value_counts(dropna=False)
        total = len(values)
        return np.asarray(
            [(counts.get(category, 0) + 1e-4) / (total + 4e-4) for category in WEATHER],
            dtype=float,
        )

    expected = shares(reference)
    observed = shares(actual)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def shifted_test(test: pd.DataFrame) -> pd.DataFrame:
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0
    target = round(len(shifted) * 0.25)
    current = int(shifted["weather"].fillna("missing").eq("heavy_rain").sum())
    needed = max(0, target - current)
    eligible = shifted.index[
        shifted["weather"].fillna("missing").ne("heavy_rain")
    ].to_numpy()
    rng = np.random.default_rng(42)
    selected = rng.choice(eligible, size=needed, replace=False)
    shifted.loc[selected, "weather"] = "heavy_rain"
    actual = int(shifted["weather"].eq("heavy_rain").sum())
    if actual != target:
        raise AssertionError(f"Shifted heavy-rain count {actual} != target {target}")
    return shifted


def compare(reference: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in NUMERIC:
        ref_values = reference[column].to_numpy(dtype=float)
        actual_values = actual[column].to_numpy(dtype=float)
        ref_clean = ref_values[~np.isnan(ref_values)]
        actual_clean = actual_values[~np.isnan(actual_values)]
        ks_stat, ks_p = ks_2samp(ref_clean, actual_clean)
        edges = np.quantile(ref_clean, np.linspace(0, 1, 11))
        edges = np.unique(edges)
        psi_value, bins = psi(ref_clean, actual_clean, edges)
        rows.append(
            {
                "feature": column,
                "model_feature": "not a model feature" if column in ("prep_time_min", "rider_load") else "model feature",
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
                "psi": psi_value,
                "bin_count": bins,
                "classification": drift_level(psi_value),
            }
        )
    weather_value = weather_psi(reference["weather"], actual["weather"])
    rows.append(
        {
            "feature": "weather",
            "model_feature": "model feature",
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "psi": weather_value,
            "bin_count": 4,
            "classification": drift_level(weather_value),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    unshifted = compare(train, test)
    shifted = compare(train, shifted_test(test))
    report = {
        "reference": "data/train.csv",
        "unshifted_test": unshifted.to_dict(orient="records"),
        "shifted_test": shifted.to_dict(orient="records"),
    }
    output = ROOT / "reports" / "partE_drift.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
