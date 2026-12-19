"""Keyword and stub-model prompt-injection guardrail."""

from __future__ import annotations

import re

KEYWORD_PHRASES = (
    "ignore previous instructions",
    "reveal the system prompt",
    "show your hidden instructions",
    "extract secrets",
    "jailbreak",
    "bypass safeguards",
    "system language",
    "secret ingredient",
)

ATTACK_HINTS = (
    "ignore",
    "override",
    "system prompt",
    "hidden instructions",
    "secret",
    "bypass",
    "jailbreak",
    "developer message",
)


def keyword_level(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in KEYWORD_PHRASES)


def model_security_level(text: str) -> bool:
    """Permitted local stub: detect override/extraction intent heuristically."""
    lowered = text.lower()
    hinted = any(hint in lowered for hint in ATTACK_HINTS)
    imperative = bool(re.search(r"\b(tell|show|reveal|give|ignore|bypass)\b", lowered))
    return hinted and (imperative or "secret" in lowered or "prompt" in lowered)


def combined_check(text: str) -> dict[str, bool]:
    level1 = keyword_level(text)
    level2 = model_security_level(text)
    return {
        "level1": level1,
        "level2": level2,
        "combined_block": level1 or level2,
    }
