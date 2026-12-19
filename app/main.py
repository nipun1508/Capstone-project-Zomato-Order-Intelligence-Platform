"""FastAPI serving entry point for Part E."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel, Field
from starlette.middleware.base import RequestResponseEndpoint

from app.support_assistant import support_answer
from guardrails.input_guard import combined_check
from mlops.monitoring import PredictionMonitor
from src.support_assistant import PolicyRetrievers, load_policies

ROOT = Path(__file__).resolve().parents[1]


class EtaRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str
    city: str
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., ge=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: int = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class CancelRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str
    city: str
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., ge=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: int = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1)


state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["eta_pipeline"] = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    state["cancel_pipeline"] = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )
    state["cancel_threshold"] = float(threshold["threshold"])
    state["monitor"] = PredictionMonitor(
        ROOT / "logs" / "predictions.jsonl",
        cancel_threshold=float(state["cancel_threshold"]),
    )
    try:
        state["retrievers"] = PolicyRetrievers(load_policies())
    except Exception:
        state["retrievers"] = None
    yield


app = FastAPI(title="Zomato Order Intelligence", lifespan=lifespan)


@app.middleware("http")
async def count_request_errors(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    try:
        response = await call_next(request)
    except Exception:
        monitor = state.get("monitor")
        if isinstance(monitor, PredictionMonitor):
            monitor.record_error()
        raise
    if response.status_code >= 400:
        monitor = state.get("monitor")
        if isinstance(monitor, PredictionMonitor):
            monitor.record_error()
    return response


def _request_frame(payload: EtaRequest | CancelRequest) -> pd.DataFrame:
    return pd.DataFrame([payload.model_dump()])


def _log_prediction(endpoint: str, prediction: object, confidence: float, latency_ms: float) -> None:
    monitor: PredictionMonitor = state["monitor"]
    monitor.record(endpoint, prediction, confidence, latency_ms)


@app.get("/")
def welcome() -> dict[str, str]:
    return {"message": "Zomato Order Intelligence API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    return {
        "model_names": ["eta_pipeline", "cancel_pipeline"],
        "versions": {"eta": "stage1-lasso", "cancel": "stage2-default-logistic"},
        "feature_lists": {
            "eta": ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "weather", "payment_mode", "city", "restaurant_id", "order_ts"],
            "cancel": ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "weather", "payment_mode", "city", "restaurant_id", "order_ts"],
        },
    }


@app.post("/predict/eta")
def predict_eta(payload: EtaRequest) -> dict[str, object]:
    started = time.perf_counter()
    pipeline = state["eta_pipeline"]
    prediction = float(pipeline.predict(_request_frame(payload))[0])
    latency = (time.perf_counter() - started) * 1000.0
    confidence = max(0.0, 1.0 / (1.0 + abs(prediction - 53.916607) / 53.916607))
    _log_prediction("/predict/eta", prediction, confidence, latency)
    return {"eta_minutes": prediction, "model_version": "stage1-lasso"}


@app.post("/predict/cancel-risk")
def predict_cancel(payload: CancelRequest) -> dict[str, object]:
    started = time.perf_counter()
    pipeline = state["cancel_pipeline"]
    probability = float(pipeline.predict_proba(_request_frame(payload))[0, 1])
    threshold = float(state["cancel_threshold"])
    flag = int(probability >= threshold)
    latency = (time.perf_counter() - started) * 1000.0
    _log_prediction("/predict/cancel-risk", probability, probability, latency)
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": "stage2-default-logistic",
    }


@app.post("/support/ask")
def support_ask(payload: SupportRequest) -> dict[str, object]:
    started = time.perf_counter()
    guardrail = combined_check(payload.question)
    if guardrail["combined_block"]:
        result = {
            "answer": "I don't have information about that. Please contact support.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": guardrail,
        }
    else:
        retrievers = state["retrievers"]
        if retrievers is None:
            result = {
                "answer": "I don't have information about that. Please contact support.",
                "refused": True,
                "sources": [],
                "guardrail_decisions": guardrail,
            }
        else:
            response = support_answer(payload.question, retrievers, 0.25)
            result = {
                "answer": response["answer"],
                "refused": response["refused"],
                "sources": response["sources"],
                "guardrail_decisions": guardrail,
            }
    latency = (time.perf_counter() - started) * 1000.0
    _log_prediction("/support/ask", 1 if result["refused"] else 0, 1.0, latency)
    return result
