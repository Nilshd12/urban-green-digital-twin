"""Allowlist-oriented redaction for event data before any output sink."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import cast

from pydantic import JsonValue

from urban_green_digital_twin.events.models import RunEvent

REDACTED = "[REDACTED]"
_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "password",
    "secret",
    "token",
)
_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_BEARER_PATTERN = re.compile(r"(?i)(bearer\s+)[^\s,;]+")


def _redact_text(value: str, secrets: tuple[str, ...]) -> str:
    redacted = value
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, REDACTED)
    redacted = _GOOGLE_KEY_PATTERN.sub(REDACTED, redacted)
    return _BEARER_PATTERN.sub(r"\1[REDACTED]", redacted)


def redact_value(value: JsonValue, secrets: Iterable[str] = ()) -> JsonValue:
    """Recursively redact sensitive keys, known values and common credential patterns."""
    known_secrets = tuple(secret for secret in secrets if secret)
    if isinstance(value, dict):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            normalized_key = key.casefold().replace("-", "_")
            if any(part in normalized_key for part in _SENSITIVE_KEY_PARTS):
                result[key] = REDACTED
            else:
                result[key] = redact_value(item, known_secrets)
        return result
    if isinstance(value, list):
        return [redact_value(item, known_secrets) for item in value]
    if isinstance(value, str):
        return _redact_text(value, known_secrets)
    return value


def redact_event(event: RunEvent, secrets: Iterable[str] = ()) -> RunEvent:
    """Return a validated copy whose complete JSON representation is safe for sinks."""
    data = cast(JsonValue, event.model_dump(mode="json"))
    redacted = redact_value(data, secrets)
    return RunEvent.model_validate(redacted)
