"""Simulate 200 API requests and print safe monitoring evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, state
from mlops.monitoring import PredictionMonitor

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    test = pd.read_csv(ROOT / "data" / "test.csv")
    model_columns = [
        "restaurant_id", "order_ts", "city", "items", "order_value_inr",
        "distance_km", "prep_time_min", "rider_load", "weather",
        "payment_mode", "promo_used",
    ]
    rows = test.dropna(subset=model_columns).head(200)
    with TestClient(app) as client:
        for _, row in rows.iterrows():
            payload = {
                "restaurant_id": int(row["restaurant_id"]),
                "order_ts": str(row["order_ts"]),
                "city": str(row["city"]),
                "items": int(row["items"]),
                "order_value_inr": float(row["order_value_inr"]),
                "distance_km": float(row["distance_km"]),
                "prep_time_min": float(row["prep_time_min"]),
                "rider_load": int(row["rider_load"]),
                "weather": str(row["weather"]),
                "payment_mode": str(row["payment_mode"]),
                "promo_used": int(row["promo_used"]),
            }
            response = client.post("/predict/cancel-risk", json=payload)
            if response.status_code != 200:
                raise AssertionError(f"Status {response.status_code}: {response.text}")
    monitor = state["monitor"]
    if not isinstance(monitor, PredictionMonitor):
        raise TypeError("API lifespan did not initialize the prediction monitor.")
    log_path = ROOT / "logs" / "predictions.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    recent = [json.loads(line) for line in lines[-200:]]
    if len(recent) != 200 or monitor.total_predictions != 200:
        raise AssertionError(
            f"Expected 200 simulation records; got {len(recent)} log rows and "
            f"{monitor.total_predictions} monitor predictions."
        )
    latencies = np.asarray([line["latency_ms"] for line in recent], dtype=float)
    if not np.isfinite(latencies).all() or np.any(latencies < 0):
        raise ValueError("Prediction latency records must be finite and non-negative.")
    percentiles = {
        "P50": float(np.percentile(latencies, 50)),
        "P95": float(np.percentile(latencies, 95)),
        "P99": float(np.percentile(latencies, 99)),
    }
    summary = {
        "requests": len(recent),
        "percentiles_ms": percentiles,
        "monitor": monitor.snapshot(),
        "sample_lines": recent[:20],
    }
    summary_path = ROOT / "logs" / "monitoring_snapshot.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
