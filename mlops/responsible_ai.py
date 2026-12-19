"""Fairness, privacy, model-card and oversight evidence for Part E."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from src.cancellation import prepare_cancellation_data

ROOT = Path(__file__).resolve().parents[1]
CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")


def fairness() -> pd.DataFrame:
    test = pd.read_csv(ROOT / "data" / "test.csv")
    pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]
    cancel_features, _ = prepare_cancellation_data(test)
    probabilities = pipeline.predict_proba(cancel_features)[:, 1]
    predicted = (probabilities >= threshold).astype(int)
    test = test.copy()
    test["predicted"] = predicted
    rows = []
    for city in CITIES:
        subset = test[test["city"] == city]
        actual = subset["cancelled"].to_numpy()
        predicted_city = subset["predicted"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(actual, predicted_city, labels=[0, 1]).ravel()
        selection = float(predicted_city.mean())
        tpr = float(tp / (tp + fn)) if tp + fn else 0.0
        fpr = float(fp / (fp + tn)) if fp + tn else 0.0
        precision = float(tp / (tp + fp)) if tp + fp else 0.0
        rows.append(
            {
                "city": city,
                "selection_rate": selection,
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "precision": precision,
                "actual_positives": int(tp + fn),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    frame = pd.DataFrame(rows)
    demographic_parity_difference = float(frame["selection_rate"].max() - frame["selection_rate"].min())
    equal_opportunity_difference = float(frame["true_positive_rate"].max() - frame["true_positive_rate"].min())
    selection_ratio = float(frame["selection_rate"].min() / frame["selection_rate"].max())
    frame.attrs["demographic_parity_difference"] = demographic_parity_difference
    frame.attrs["equal_opportunity_difference"] = equal_opportunity_difference
    frame.attrs["selection_ratio"] = selection_ratio
    return frame


def privacy_table() -> list[dict[str, str]]:
    privacy = []
    csv_paths = [
        "orders.csv",
        "customers.csv",
        "restaurants.csv",
        "interactions.csv",
        "tickets.csv",
        "anomaly_truth.csv",
    ]
    for name in csv_paths:
        frame = pd.read_csv(ROOT / "data" / name)
        for column in frame.columns:
            lowered = column.lower()
            if lowered.endswith("_id") or lowered in {"ticket_id", "doc_id", "order_id", "customer_id", "user_id", "restaurant_id"}:
                classification = "direct identifier" if lowered in {"order_id", "customer_id", "user_id", "ticket_id"} else "quasi-identifier"
            elif lowered in {"city", "text", "email", "phone", "address"}:
                classification = "quasi-identifier"
            else:
                classification = "non-identifying"
            privacy.append({"file": name, "column_or_key": column, "classification": classification, "decision": "exclude or pseudonymise identifiers"})
    for name in ("help_center.json", "golden_set.json"):
        frame = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
        keys = sorted(set().union(*(item.keys() for item in frame)))
        for key in keys:
            classification = "quasi-identifier" if key in {"doc_id", "expected_doc_id"} else "non-identifying"
            privacy.append({"file": name, "column_or_key": key, "classification": classification, "decision": "retain as policy metadata"})
    return privacy


def write_documents() -> None:
    fair = fairness()
    dpd = fair.attrs["demographic_parity_difference"]
    eod = fair.attrs["equal_opportunity_difference"]
    ratio = fair.attrs["selection_ratio"]
    privacy = privacy_table()
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    (docs / "model_card_eta.md").write_text(
        """# ETA Model Card

## Intended use
Estimate delivery time for a Zomato-style order at order quote time.

## Training data
The original Part A 9,568-row training split from 12,000 cleaned orders.

## Metrics
Baseline test RMSE: 14.749624 minutes. Selected Lasso test RMSE: 4.917324
minutes. Test MAE: 3.529940 minutes. Test R-squared: 0.888845.

## Segment metrics
City, weather, peak/off-peak and short/medium/long distance results are in
reports/partB_eta_model.md. Missing-distance and extreme-distance segments
require separate monitoring.

## Limitations
The data are synthetic and feature timing may differ from production.

## Ethical considerations
ETA estimates should not be used to penalize riders or infer protected
traits. They should be calibrated and monitored for customer communication.
""",
        encoding="utf-8",
    )
    (docs / "model_card_cancel_risk.md").write_text(
        f"""# Cancellation-Risk Model Card

## Intended use
Rank order cancellation risk for operational review using order-time features.

## Training data
The original Part A 9,568-row stratified training split. Refund and delivery
completion fields are excluded.

## Metrics
Test ROC-AUC: 0.805942. Test PR-AUC: 0.340691. Test precision:
0.210046. Test recall: 0.585987. Threshold: 0.10.

## Segment metrics
See the five-city fairness table in reports/partE_serving_and_responsible_ai.md.
Demographic parity difference: {dpd:.6f}. Equal-opportunity difference:
{eod:.6f}. Selection ratio: {ratio:.6f}.

## Limitations
Small positive counts in city segments create uncertainty. The model is based
on synthetic data and should not make autonomous account or rider decisions.

## Ethical considerations
Use human oversight, fairness monitoring and no-identifier logging. The model
must not be used to infer protected personal attributes.
""",
        encoding="utf-8",
    )
    (docs / "decisions.md").write_text(
        """# Decision Records

## DR-001
Context: cancellation data are highly imbalanced.
Decision: use PR-AUC and an OOF cost threshold rather than accuracy.
Consequence: threshold can reduce false negatives but increase false positives.

## DR-002
Context: refund and delivery-time fields leak outcomes.
Decision: exclude both from operational cancellation models.
Consequence: lower optimistic leakage but lower apparent test discrimination.

## DR-003
Context: the support assistant can hallucinate unsupported answers.
Decision: use cosine similarity refusal, output masking and input guardrails.
Consequence: some valid low-similarity questions are refused.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Model drift | medium | medium | PSI/KS monitoring and retraining gate |
| Data privacy | low | high | no raw prediction identifiers; pseudonymisation not required |
| Fairness disparity | medium | medium | city monitoring and human review |
| Hallucinated support answer | medium | high | grounding threshold and exact refusal |
""",
        encoding="utf-8",
    )
    (ROOT / "reports" / "partE_privacy_table.json").write_text(
        json.dumps(privacy, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    fair = fairness()
    write_documents()
    print(fair.to_json(orient="records", indent=2))
    print(
        json.dumps(
            {
                "demographic_parity_difference": fair.attrs["demographic_parity_difference"],
                "equal_opportunity_difference": fair.attrs["equal_opportunity_difference"],
                "selection_ratio": fair.attrs["selection_ratio"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
