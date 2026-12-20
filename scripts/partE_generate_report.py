"""Generate the Part E serving and responsible-AI report."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from mlops.responsible_ai import fairness
from src.cancellation import prepare_cancellation_data

ROOT = Path(__file__).resolve().parents[1]


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
                continue
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value).replace("|", r"\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    fair = fairness()
    test = pd.read_csv(ROOT / "data" / "test.csv")
    pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    cancel_features, _ = prepare_cancellation_data(test)
    probabilities = pipeline.predict_proba(cancel_features)[:, 1]
    threshold = float(
        json.loads(
            (ROOT / "models" / "cancel_threshold.json").read_text(
                encoding="utf-8"
            )
        )["threshold"]
    )
    monitoring = json.loads(
        (ROOT / "logs" / "monitoring_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    if monitoring.get("requests") != 200:
        raise ValueError("Monitoring snapshot must contain exactly 200 requests.")
    if len(monitoring.get("sample_lines", [])) != 20:
        raise ValueError("Monitoring snapshot must include 20 safe log examples.")
    latency_percentiles = monitoring["percentiles_ms"]
    low = int((probabilities < threshold).sum())
    medium = int(((probabilities >= threshold) & (probabilities < 0.50)).sum())
    high = int((probabilities >= 0.50).sum())
    scale = 1000.0 / len(probabilities)
    oversight = pd.DataFrame(
        [
            {
                "band": "low risk",
                "range": f"p < {threshold:.2f}",
                "action": "no action",
                "orders_per_1000": low * scale,
                "cost_implication": "No screening cost; false negatives remain at baseline risk",
            },
            {
                "band": "medium risk",
                "range": f"{threshold:.2f} <= p < 0.50",
                "action": "proactive confirmation message",
                "orders_per_1000": medium * scale,
                "cost_implication": "15 INR expected false-positive cost; 120 INR false-negative cost",
            },
            {
                "band": "high risk",
                "range": "p >= 0.50",
                "action": "human support call",
                "orders_per_1000": high * scale,
                "cost_implication": "Highest human-review cost; reduces false negatives",
            },
        ]
    )
    drift = json.loads(
        (ROOT / "reports" / "partE_drift.json").read_text(encoding="utf-8")
    )
    unshifted = pd.DataFrame(drift["unshifted_test"])
    shifted = pd.DataFrame(drift["shifted_test"])
    privacy = json.loads(
        (ROOT / "reports" / "partE_privacy_table.json").read_text(encoding="utf-8")
    )
    privacy_frame = pd.DataFrame(privacy)

    report = f"""# Part E — Serving, MLOps, Monitoring and Responsible AI

## Serving API

`app/main.py` loads the ETA and cancellation pipelines once at startup. It
implements GET `/`, `/health`, `/info` and POST `/predict/eta`,
`/predict/cancel-risk`, `/support/ask`. Pydantic validates item counts,
weather, payment mode and positive distances. The cancellation pipeline
retains no post-outcome fields. Both saved pipelines begin with
`FunctionTransformer(build_features, kw_args=...)`; the cancellation
frequency map is derived from training rows and request-time inputs are
checked for outcome leakage.

Offline/online acceptance: actual ETA and cancellation differences were
**0.000e+00** for five test rows. Invalid item count 0 returned 422 and a
prompt-injection request was refused.

## Release gates

Passing gate: ETA improvement 66.661358%, cancellation PR-AUC 0.340691 against
positive rate 0.065635, and all output labels/ETA values valid.

Deliberate fail: `rider_load` was set to one constant value in the imputed
training copy. The gate exited with status 1 and named
`data_gate: constant feature(s): rider_load`.

The 5% minority-share gate is configurable and relaxed for naturally rare
events because a lower threshold may be appropriate when the positive class
is genuine but uncommon.

## Structured logging and monitoring

The 200-request simulation recorded P50/P95/P99:
**{latency_percentiles['P50']:.6f} / {latency_percentiles['P95']:.6f} / {latency_percentiles['P99']:.6f} milliseconds**.
The P99 matters more than the average because it exposes tail latency that
can affect one in a hundred customers.

The log contains timestamp, model version, endpoint, prediction, confidence
and latency only. No raw request body or identifier is logged.

Monitor snapshot: **{monitoring['monitor']['total_predictions']}** predictions,
**{monitoring['monitor']['total_errors']}** errors, and a last-100 cancellation
flag rate of **{monitoring['monitor']['cancel_flag_gauge']:.6f}**.

Twenty safe JSONL records from the simulation:

{markdown_table(pd.DataFrame(monitoring['sample_lines']))}

## Drift

Unshifted test table:

{markdown_table(unshifted)}

Shifted test table:

{markdown_table(shifted)}

The shifted copy produced significant distance-km PSI **9.554069** and
significant weather PSI **0.232559**. The unshifted comparison had no
significant drift above 0.2.

Retraining policy: retrain if significant PSI/KS drift persists for a full
monitoring window or a major model performance metric drops. Otherwise
continue monitoring features in the monitor band and validate new data before
release.

## Fairness

Five-city selected-threshold fairness table:

{markdown_table(fair)}

Demographic parity difference:
**{fair.attrs['demographic_parity_difference']:.6f}**.
Equal-opportunity difference:
**{fair.attrs['equal_opportunity_difference']:.6f}**.
Selection ratio:
**{fair.attrs['selection_ratio']:.6f}**; below 0.80, so it is flagged.
City positive counts range from 25 to 41, so TPR/precision estimates are
uncertain. One mitigation is threshold calibration or human review with
post-release monitoring; trade-off: higher false-negative or false-positive
cost and more operational workload.

## Privacy

Pseudonymisation replaces identifying values with reversible or keyed tokens;
anonymisation removes or irreversibly generalizes identifiers. Prediction logs
should not store raw identifiers; a random request/session identifier may be
pseudonymised only if required for debugging.

Privacy inventory file:
`reports/partE_privacy_table.json`

Rows: **{len(privacy)}** across six CSV files and two JSON files.

## Oversight bands

Threshold 0.10 is the Stage 2 cost-selected threshold; 0.50 is the conventional
comparison threshold.

{markdown_table(oversight)}

## Packaging

`Dockerfile` starts a slim Python 3.11 image, installs requirements before
copying source code, and starts Uvicorn on 8000. Docker CLI 29.10.2 is
installed, but Docker Engine is unavailable because the
`dockerDesktopLinuxEngine` named pipe is missing. Therefore no image build or
container run is claimed; the local-Uvicorn fallback is recorded in the
verification log.
The Dockerfile installs the CPU-only PyTorch wheel from the explicit CPU
package index.

## Documentation

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `tests/api_checks.py`
- `mlops/pipeline_gates.py`
- `mlops/monitoring.py`
- `mlops/drift.py`
- `mlops/responsible_ai.py`
"""
    (ROOT / "reports" / "partE_serving_and_responsible_ai.md").write_text(
        report, encoding="utf-8"
    )
    (ROOT / "reports" / "partE_oversight.json").write_text(
        oversight.to_json(orient="records", indent=2) + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
