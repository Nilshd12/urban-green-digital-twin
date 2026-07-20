"""Strict JSON normalization and redacted structured-output diagnostics."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError

from urban_green_digital_twin.agents.models import (
    AgentOutputValidationAttempt,
    InvalidAgentOutputDiagnostic,
    OutputSerializationDiagnostic,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.events.redaction import redact_value

_JSON_FENCE = re.compile(
    r"\A```json[ \t]*\r?\n(?P<body>.*)\r?\n```[ \t]*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)
_JSON_SERIALIZATION_ERROR = re.compile(
    r"\AObject of type (?P<type>[A-Za-z_][A-Za-z0-9_.]*) is not JSON serializable\Z"
)


class InvalidAgentOutputError(RuntimeError):
    """Terminal, safely reportable structured-output validation error."""

    def __init__(self, diagnostic: InvalidAgentOutputDiagnostic) -> None:
        self.diagnostic = diagnostic
        types = ",".join(diagnostic.error_types)
        paths = ",".join(diagnostic.field_paths) or "$"
        super().__init__(
            "INVALID_AGENT_OUTPUT: "
            f"role={diagnostic.agent_role} schema={diagnostic.expected_schema} "
            f"types={types} paths={paths} "
            f"attempts={diagnostic.validation_attempts} "
            f"repairs={diagnostic.repair_attempts}"
        )


class OutputSerializationError(RuntimeError):
    """Terminal, safely reportable failure after successful schema validation."""

    def __init__(self, diagnostic: OutputSerializationDiagnostic) -> None:
        self.diagnostic = diagnostic
        path = f" path={diagnostic.field_path}" if diagnostic.field_path else ""
        super().__init__(
            "OUTPUT_SERIALIZATION_ERROR: "
            f"role={diagnostic.agent_role} schema={diagnostic.expected_schema} "
            f"type={diagnostic.unsupported_type}{path}"
        )


def classify_output_serialization_error(
    *,
    role: AgentRole,
    schema: type[BaseModel],
    error: TypeError,
    field_path: str | None = None,
) -> OutputSerializationDiagnostic | None:
    """Classify only Python's specific JSON unsupported-type error."""
    matched = _JSON_SERIALIZATION_ERROR.fullmatch(str(error))
    if matched is None:
        return None
    return OutputSerializationDiagnostic(
        agent_role=role.value,
        expected_schema=schema.__name__,
        unsupported_type=matched.group("type"),
        field_path=field_path,
    )


def normalize_json_object(text: str) -> dict[str, object]:
    """Parse one JSON object, accepting only an optional single JSON fence."""
    normalized = text.strip()
    fenced = _JSON_FENCE.fullmatch(normalized)
    if fenced is not None:
        normalized = fenced.group("body").strip()
    value = json.loads(normalized)
    if not isinstance(value, dict):
        raise ValueError("top-level response must be a JSON object")
    return value


def validate_structured_output[T: BaseModel](schema: type[T], value: object) -> T:
    """Normalize text when needed and apply the authoritative Pydantic schema."""
    normalized = normalize_json_object(value) if isinstance(value, str) else value
    return schema.model_validate(normalized)


def build_output_diagnostic(
    *,
    role: AgentRole,
    model_name: str,
    schema: type[BaseModel],
    value: object,
    error: Exception,
    validation_attempts: int,
    secrets: Iterable[str] = (),
    native_output_schema: bool,
    previous: InvalidAgentOutputDiagnostic | None = None,
) -> InvalidAgentOutputDiagnostic:
    """Build a bounded diagnostic without retaining the complete model response."""
    secret_values = tuple(secrets)
    error_types, field_paths, invalid_value_summaries = _error_details(error, secret_values)
    attempt = AgentOutputValidationAttempt(
        error_types=error_types[:20],
        field_paths=field_paths[:20],
        invalid_value_summaries=dict(tuple(invalid_value_summaries.items())[:20]),
        response_preview=_safe_preview(value, secret_values),
    )
    initial_error = None
    repair_error = None
    if validation_attempts == 1:
        initial_error = attempt
    else:
        if previous is not None:
            initial_error = previous.initial_validation_error or _attempt_from_diagnostic(previous)
        repair_error = attempt
    return InvalidAgentOutputDiagnostic(
        agent_role=role.value,
        model_name=model_name,
        expected_schema=schema.__name__,
        error_types=attempt.error_types,
        field_paths=attempt.field_paths,
        invalid_value_summaries=attempt.invalid_value_summaries,
        response_preview=attempt.response_preview,
        validation_attempts=validation_attempts,
        repair_attempts=max(0, validation_attempts - 1),
        native_output_schema=native_output_schema,
        initial_validation_error=initial_error,
        repair_validation_error=repair_error,
    )


def _attempt_from_diagnostic(
    diagnostic: InvalidAgentOutputDiagnostic,
) -> AgentOutputValidationAttempt:
    return AgentOutputValidationAttempt(
        error_types=diagnostic.error_types,
        field_paths=diagnostic.field_paths,
        invalid_value_summaries=diagnostic.invalid_value_summaries,
        response_preview=diagnostic.response_preview,
    )


def _error_details(
    error: Exception,
    secrets: Iterable[str],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    if isinstance(error, ValidationError):
        details = error.errors(include_url=False, include_context=False, include_input=True)
        error_types = tuple(dict.fromkeys(str(item["type"]) for item in details))
        field_paths = tuple(dict.fromkeys(_field_path(tuple(item["loc"])) for item in details))
        invalid_value_summaries: dict[str, str] = {}
        for item in details:
            field_path = _field_path(tuple(item["loc"]))
            if "input" in item and field_path not in invalid_value_summaries:
                invalid_value_summaries[field_path] = _safe_preview(item["input"], secrets)
        return error_types or ("validation_error",), field_paths, invalid_value_summaries
    if isinstance(error, json.JSONDecodeError):
        return ("json_invalid",), ("$",), {}
    if isinstance(error, ValueError):
        return ("object_type",), ("$",), {}
    return (type(error).__name__,), ("$",), {}


def _field_path(location: tuple[object, ...]) -> str:
    if not location:
        return "$"
    parts = [f"[{item}]" if isinstance(item, int) else f".{item}" for item in location]
    return "$" + "".join(parts)


def _safe_preview(value: object, secrets: Iterable[str]) -> str:
    if isinstance(value, BaseModel):
        candidate: JsonValue = cast(JsonValue, value.model_dump(mode="json"))
    elif isinstance(value, (dict, list, str, int, float, bool)) or value is None:
        candidate = cast(JsonValue, value)
    else:
        candidate = type(value).__name__
    redacted = redact_value(candidate, secrets)
    rendered = (
        redacted
        if isinstance(redacted, str)
        else json.dumps(redacted, ensure_ascii=False, separators=(",", ":"))
    )
    return " ".join(rendered.split())[:240]
