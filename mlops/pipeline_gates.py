"""Release gates for Part E data, model and output quality."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from src.cancellation import prepare_cancellation_data

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
TRAIN_IMPUTED_PATH = ROOT / "data" / "train_imputed.csv"


def data_quality_gate(frame: pd.DataFrame) -> dict[str, object]:
    reasons: list[str] = []
    passed = True
    if frame.isna().sum().sum() != 0:
        passed = False
        reasons.append("data_gate: missing values remain after imputation")
    if "cancelled" not in frame or not frame["cancelled"].isin([0, 1]).all():
        passed = False
        reasons.append("data_gate: cancelled is not binary")
    numeric = frame.select_dtypes(include=[np.number])
    constant = [column for column in numeric if numeric[column].nunique(dropna=False) <= 1]
    if constant:
        passed = False
        reasons.append("data_gate: constant feature(s): " + ", ".join(constant))
    if "cancelled" in frame:
        minority = float(frame["cancelled"].value_counts(normalize=True).min())
        if minority < 0.05:
            passed = False
            reasons.append(f"data_gate: minority share {minority:.6f} below 0.05")
    return {"passed": passed, "reasons": reasons}


def model_gate() -> dict[str, object]:
    reasons: list[str] = []
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    eta_prediction = eta.predict(test.drop(columns=["delivery_time_min"]))
    baseline = float(train["delivery_time_min"].mean())
    baseline_prediction = np.full(len(test), baseline)
    eta_rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_prediction)))
    baseline_rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], baseline_prediction)))
    improvement = 1.0 - eta_rmse / baseline_rmse
    if improvement < 0.30:
        reasons.append(f"model_gate: ETA improvement {improvement:.6f} below 0.30")

    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    cancel_features, _ = prepare_cancellation_data(test)
    cancel_probability = cancel.predict_proba(cancel_features)[:, 1]
    positive_rate = float(test["cancelled"].mean())
    pr_auc = float(average_precision_score(test["cancelled"], cancel_probability))
    if pr_auc < 2.0 * positive_rate:
        reasons.append(f"model_gate: PR-AUC {pr_auc:.6f} below twice positive rate {2.0 * positive_rate:.6f}")
    if np.isnan(cancel_probability).any():
        reasons.append("model_gate: cancellation probabilities contain NaN")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "eta_rmse": eta_rmse,
        "baseline_rmse": baseline_rmse,
        "improvement": improvement,
        "cancel_pr_auc": pr_auc,
        "positive_rate": positive_rate,
    }


def output_gate() -> dict[str, object]:
    reasons: list[str] = []
    test = pd.read_csv(TEST_PATH)
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    cancel_features, _ = prepare_cancellation_data(test)
    probabilities = cancel.predict_proba(cancel_features)[:, 1]
    threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]
    labels = (probabilities >= threshold).astype(int)
    if not set(np.unique(labels)).issubset({0, 1}):
        reasons.append("output_gate: cancellation labels are not exclusively 0 or 1")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    eta_predictions = eta.predict(test)
    if not np.isfinite(eta_predictions).all() or np.any(eta_predictions <= 0):
        reasons.append("output_gate: ETA predictions are not all finite and positive")
    unique, counts = np.unique(labels, return_counts=True)
    label_counts = {str(int(value)): int(count) for value, count in zip(unique, counts)}
    return {"passed": not reasons, "reasons": reasons, "eta_min": float(np.min(eta_predictions)), "label_counts": label_counts}


def run_gates(train_override: pd.DataFrame | None = None) -> dict[str, object]:
    train = pd.read_csv(TRAIN_IMPUTED_PATH) if train_override is None else train_override
    data = data_quality_gate(train)
    model = model_gate()
    output = output_gate()
    passed = bool(data["passed"] and model["passed"] and output["passed"])
    return {"passed": passed, "data": data, "model": model, "output": output}


def main() -> int:
    failing = "--fail" in sys.argv
    train_override = None
    if failing:
        train_override = pd.read_csv(TRAIN_IMPUTED_PATH)
        train_override["rider_load"] = 1.0
    result = run_gates(train_override)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
