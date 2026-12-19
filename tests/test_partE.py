"""Focused tests for Part E serving and MLOps artifacts."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.drift import compare, shifted_test
from mlops.pipeline_gates import output_gate, run_gates
from mlops.responsible_ai import fairness

ROOT = Path(__file__).resolve().parents[1]


class PartETests(unittest.TestCase):
    def test_api_lifecycle_and_endpoints(self) -> None:
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/info").status_code, 200)
            frame = pd.read_csv(ROOT / "data" / "test.csv")
            row = frame.dropna().iloc[0]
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
            self.assertEqual(client.post("/predict/eta", json=payload).status_code, 200)
            self.assertEqual(client.post("/predict/cancel-risk", json=payload).status_code, 200)
            payload["items"] = 0
            self.assertEqual(client.post("/predict/eta", json=payload).status_code, 422)

    def test_release_gates_pass_and_fail_with_reason(self) -> None:
        passing = run_gates()
        self.assertTrue(passing["passed"])
        failing_frame = pd.read_csv(ROOT / "data" / "train_imputed.csv")
        failing_frame["rider_load"] = 1.0
        failing = run_gates(failing_frame)
        self.assertFalse(failing["passed"])
        self.assertIn("rider_load", " ".join(failing["data"]["reasons"]))
        self.assertTrue(output_gate()["passed"])

    def test_drift_shifted_distance_and_weather(self) -> None:
        train = pd.read_csv(ROOT / "data" / "train.csv")
        test = pd.read_csv(ROOT / "data" / "test.csv")
        unshifted = compare(train, test)
        shifted = compare(train, shifted_test(test))
        distance_shifted = shifted.loc[shifted.feature == "distance_km", "psi"].iloc[0]
        distance_unshifted = unshifted.loc[unshifted.feature == "distance_km", "psi"].iloc[0]
        self.assertGreater(distance_shifted, 0.2)
        self.assertLess(distance_unshifted, 0.2)
        weather = shifted.loc[shifted.feature == "weather", "psi"].iloc[0]
        self.assertGreater(weather, 0.2)

    def test_fairness_and_document_artifacts(self) -> None:
        fair = fairness()
        self.assertEqual(len(fair), 5)
        self.assertIn("demographic_parity_difference", fair.attrs)
        self.assertGreater(fair.attrs["selection_ratio"], 0.0)
        for name in [
            "model_card_eta.md",
            "model_card_cancel_risk.md",
            "decisions.md",
        ]:
            self.assertTrue((ROOT / "docs" / name).is_file())
        self.assertTrue((ROOT / "reports" / "partE_serving_and_responsible_ai.md").is_file())
        privacy = json.loads((ROOT / "reports" / "partE_privacy_table.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(privacy), 38)

    def test_packaging_and_monitoring_artifacts(self) -> None:
        self.assertTrue((ROOT / "Dockerfile").is_file())
        self.assertTrue((ROOT / ".dockerignore").is_file())
        log = ROOT / "logs" / "predictions.jsonl"
        self.assertTrue(log.is_file())
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        self.assertGreaterEqual(len(lines), 200)
        required = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
        self.assertTrue(all(required.issubset(line) for line in lines[-20:]))


if __name__ == "__main__":
    unittest.main()
