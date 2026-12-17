"""Helpers for reading Google API error details (shared by the LLM and embedding clients)."""

from __future__ import annotations

import re
from typing import Any

_RETRY_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$")


def _error_details(exc: Any) -> list[dict[str, Any]]:
    details = getattr(exc, "details", None)
    error = details.get("error") if isinstance(details, dict) else None
    items = error.get("details") if isinstance(error, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def retry_after_s(exc: Any) -> float | None:
    """Server-suggested wait from a google.rpc.RetryInfo error detail (e.g. "17s"), if any.

    Quota 429s carry one; honouring it beats blind exponential backoff, which gives up long
    before a per-minute quota window resets.
    """
    for item in _error_details(exc):
        if str(item.get("@type", "")).endswith("RetryInfo"):
            match = _RETRY_DELAY.match(str(item.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None


def is_daily_quota_error(exc: Any) -> bool:
    """A 429 for a per-day quota: retrying cannot succeed until the quota resets."""
    for item in _error_details(exc):
        if str(item.get("@type", "")).endswith("QuotaFailure"):
            for violation in item.get("violations") or []:
                if "PerDay" in str(violation.get("quotaId", "")):
                    return True
    return "per day" in str(getattr(exc, "message", "") or "").lower()
