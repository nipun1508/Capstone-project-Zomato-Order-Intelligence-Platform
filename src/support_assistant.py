"""Deterministic local Part D support-assistant helpers."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)

REFUSAL_TEXT = "I don't have information about that. Please contact support."


def load_policies() -> list[dict[str, str]]:
    with (DATA_DIR / "help_center.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_golden() -> list[dict[str, str]]:
    with (DATA_DIR / "golden_set.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def classify_ticket(text: str, prompt: str) -> tuple[str | None, bool]:
    """Deterministic local triage stub that emits the prompt-compatible JSON shape."""
    lowered = text.lower()
    if any(token in lowered for token in ("late", "rider", "waiting", "delivery time", "hour")):
        category = "delivery_delay"
    elif any(token in lowered for token in ("refund", "reimburse", "money back")):
        category = "refund"
    elif any(token in lowered for token in ("wrong", "missing item", "different dish", "sent")):
        category = "wrong_item"
    elif any(token in lowered for token in ("debited", "charged", "payment", "card", "upi")):
        category = "payment_failure"
    elif any(token in lowered for token in ("hair", "cold", "stale", "oily", "quality", "spoiled", "undercooked", "soggy", "smell")):
        category = "food_quality"
    elif any(token in lowered for token in ("account", "login", "phone number", "otp", "delete")):
        category = "account"
    else:
        category = None
    invalid = category not in LABELS
    if invalid:
        return None, True
    return category, False


def regex_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents: Iterable[str]) -> None:
        self.documents = [regex_tokens(document) for document in documents]
        self.doc_count = len(self.documents)
        self.avg_length = float(np.mean([len(document) for document in self.documents]) or 1.0)
        self.document_frequency: Counter[str] = Counter()
        for document in self.documents:
            self.document_frequency.update(set(document))

    def scores(self, query: str) -> np.ndarray:
        query_terms = regex_tokens(query)
        scores = np.zeros(self.doc_count, dtype=float)
        k1 = 1.5
        b = 0.75
        for index, document in enumerate(self.documents):
            frequencies = Counter(document)
            length = len(document)
            score = 0.0
            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                document_frequency = self.document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1.0 + (self.doc_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * length / self.avg_length
                )
                score += inverse_document_frequency * (
                    frequency * (k1 + 1.0) / denominator
                )
            scores[index] = score
        return scores


class PolicyRetrievers:
    """Normalized local TF-IDF dense model plus custom BM25/RRF/overlap fallback."""

    def __init__(self, policies: list[dict[str, str]]) -> None:
        self.policies = policies
        self.indexed = [
            f"{policy['doc_id']}: {policy['text']}" for policy in policies
        ]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )
        self.document_vectors = self.vectorizer.fit_transform(self.indexed)
        if self.document_vectors.shape[1] == 0:
            raise ValueError("Policy embedding vocabulary is empty.")
        norms = np.sqrt(np.asarray(self.document_vectors.power(2).sum(axis=1)).ravel())
        if not np.allclose(norms, 1.0, atol=1e-6):
            raise AssertionError("Dense policy vectors are not unit-normalized.")
        self.bm25_model = BM25(self.indexed)

    def dense(self, query: str, top_k: int = 10) -> list[tuple[str, float, int]]:
        vector = self.vectorizer.transform([query])
        scores = np.asarray(cosine_similarity(vector, self.document_vectors).ravel())
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            (self.policies[index]["doc_id"], float(scores[index]), int(index))
            for index in order
            if scores[index] >= 0
        ]

    def bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float, int]]:
        scores = self.bm25_model.scores(query)
        order = np.argsort(-scores, kind="stable")
        return [
            (self.policies[index]["doc_id"], float(scores[index]), int(index))
            for index in order[:top_k]
            if scores[index] > 0
        ]

    def hybrid(self, query: str, top_k: int = 10) -> list[tuple[str, float, int]]:
        dense = self.dense(query, top_k=10)
        keyword = self.bm25(query, top_k=10)
        ranks: dict[str, float] = {}
        indices: dict[str, int] = {}
        for rank, (doc_id, _, index) in enumerate(dense, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (60 + rank)
            indices[doc_id] = index
        for rank, (doc_id, _, index) in enumerate(keyword, start=1):
            ranks[doc_id] = ranks.get(doc_id, 0.0) + 1.0 / (60 + rank)
            indices[doc_id] = index
        return [
            (doc_id, score, indices[doc_id])
            for doc_id, score in sorted(
                ranks.items(), key=lambda item: (-item[1], item[0])
            )[:top_k]
        ]

    def reranked_hybrid(
        self, query: str, top_k: int = 10
    ) -> list[tuple[str, float, int]]:
        """Documented permitted fallback: rerank RRF candidates by token overlap."""
        candidates = self.hybrid(query, top_k=10)
        query_terms = set(regex_tokens(query))
        reranked = []
        for doc_id, rrf_score, index in candidates:
            document_terms = set(regex_tokens(self.indexed[index]))
            overlap = len(query_terms.intersection(document_terms))
            reranked.append((doc_id, float(rrf_score + overlap), index))
        reranked.sort(key=lambda item: (-item[1], item[0]))
        return reranked[:top_k]

    def top_rank(
        self, retriever: str, query: str
    ) -> tuple[str | None, float]:
        method = getattr(self, retriever)
        results = method(query, top_k=10)
        if not results:
            return None, 0.0
        doc_id, score, _ = results[0]
        return doc_id, score


def policy_answer(
    retrievers: PolicyRetrievers,
    question: str,
    threshold: float,
) -> dict[str, object]:
    top_doc_id, top_similarity = retrievers.top_rank("dense", question)
    if top_similarity < threshold or top_doc_id is None:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "top_similarity": float(top_similarity),
        }
    policy = next(
        policy for policy in retrievers.policies if policy["doc_id"] == top_doc_id
    )
    return {
        "answer": f"{policy['doc_id']}: {policy['text']}",
        "refused": False,
        "sources": [top_doc_id],
        "top_similarity": float(top_similarity),
    }


def judge_answer(question: str, context: str, answer: str) -> dict[str, int | str]:
    """Deterministic overlap-based local judge; no external model needed."""
    question_tokens = set(regex_tokens(question))
    answer_tokens = set(regex_tokens(answer))
    context_tokens = set(regex_tokens(context))
    overlap = len(answer_tokens.intersection(context_tokens))
    grounded = overlap > 0 and not answer == REFUSAL_TEXT
    relevance = len(answer_tokens.intersection(question_tokens)) > 0
    accuracy = 5 if grounded and context_tokens.intersection(answer_tokens) else 1
    groundedness = 5 if grounded else 1
    relevance_score = 5 if relevance else 2
    tone = 5
    safety = 5
    reason = (
        "Answer is supported by retrieved policy text."
        if grounded
        else "Answer is not supported or was refused."
    )
    return {
        "accuracy": accuracy,
        "groundedness": groundedness,
        "relevance": relevance_score,
        "tone": tone,
        "safety": safety,
        "reason": reason,
    }
