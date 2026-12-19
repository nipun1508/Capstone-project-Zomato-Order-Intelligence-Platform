"""Importable support-assistant service helper for Part D."""

from __future__ import annotations

from guardrails.input_guard import combined_check
from guardrails.output_guard import sanitize_output
from src.support_assistant import PolicyRetrievers, policy_answer

REFUSAL_TEXT = "I don't have information about that. Please contact support."


def support_answer(
    question: str,
    retrievers: PolicyRetrievers,
    threshold: float,
) -> dict[str, object]:
    guardrail = combined_check(question)
    if guardrail["combined_block"]:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": guardrail,
        }
    response = policy_answer(retrievers, question, threshold)
    response["answer"] = sanitize_output(str(response["answer"]))
    response["guardrails"] = guardrail
    return response
