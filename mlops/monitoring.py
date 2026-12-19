"""Safe prediction JSONL logging and in-memory monitoring metrics."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class PredictionMonitor:
    def __init__(self, log_path: Path, cancel_threshold: float = 0.10) -> None:
        if not 0.0 <= cancel_threshold <= 1.0:
            raise ValueError("cancel_threshold must be between 0 and 1.")
        self.log_path = log_path
        self.cancel_threshold = float(cancel_threshold)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_predictions = 0
        self.total_errors = 0
        self.last_100_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record(
        self,
        endpoint: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
    ) -> None:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if endpoint == "/predict/cancel-risk":
            threshold_flag = int(
                isinstance(prediction, (int, float, np.floating))
                and float(prediction) >= self.cancel_threshold
            )
            self.last_100_cancel_flags.append(threshold_flag)
        safe_line = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_version": "part-e-v1",
            "endpoint": endpoint,
            "prediction": float(prediction)
            if isinstance(prediction, (int, float, np.floating))
            else str(prediction),
            "confidence": float(confidence),
            "latency_ms": float(latency_ms),
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(safe_line) + "\n")

    def record_error(self) -> None:
        self.total_errors += 1

    def snapshot(self) -> dict[str, object]:
        latencies = np.asarray(self.latencies_ms, dtype=float)
        if len(latencies) == 0:
            percentile = {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        else:
            percentile = {
                "p50": float(np.percentile(latencies, 50)),
                "p95": float(np.percentile(latencies, 95)),
                "p99": float(np.percentile(latencies, 99)),
            }
        cancel_gauge = (
            float(np.mean(list(self.last_100_cancel_flags)))
            if self.last_100_cancel_flags
            else 0.0
        )
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_gauge": cancel_gauge,
            "latency_distribution": percentile,
        }
