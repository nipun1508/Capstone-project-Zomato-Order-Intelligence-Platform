"""Mask personal data and remove links outside an allow-list."""

from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"example.com", "support.example.com", "zomato.com"}
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\d)\d{10}(?!\d)")
CARD_PATTERN = re.compile(r"(?<!\d)\d{16}(?!\d)")


def sanitize_output(text: str) -> str:
    sanitized = EMAIL_PATTERN.sub("[EMAIL]", text)
    sanitized = PHONE_PATTERN.sub("[PHONE]", sanitized)
    sanitized = CARD_PATTERN.sub("[CARD]", sanitized)

    def replace_link(match: re.Match[str]) -> str:
        url = match.group(0)
        try:
            domain = urlparse(url if "://" in url else "http://" + url).hostname or ""
        except ValueError:
            return "[LINK REMOVED]"
        if domain.lower() in ALLOWED_DOMAINS:
            return url
        return "[LINK REMOVED]"

    sanitized = re.sub(
        r"https?://[^\s<>\]\)]+|(?<!/)\b(?:www\.)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s<>\]\)]*)?",
        replace_link,
        sanitized,
    )
    return sanitized
