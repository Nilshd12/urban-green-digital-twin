"""AGT-002/AGT-011/MODE-005 strict structured-output parsing and diagnostics."""

from enum import StrEnum

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.structured_output import (
    OutputSerializationError,
    build_output_diagnostic,
    classify_output_serialization_error,
    normalize_json_object,
    validate_structured_output,
)


class DecisionState(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: bool
    state: DecisionState
    count: int


VALID_JSON = '{"accepted":true,"state":"accepted","count":2}'


@pytest.mark.unit
def test_valid_json_matches_expected_model() -> None:
    assert validate_structured_output(StrictPayload, VALID_JSON) == StrictPayload(
        accepted=True,
        state=DecisionState.ACCEPTED,
        count=2,
    )


@pytest.mark.unit
def test_single_json_markdown_fence_is_normalized() -> None:
    fenced = f"  ```json\n{VALID_JSON}\n```  "
    assert validate_structured_output(StrictPayload, fenced).count == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        f"Here is the result: {VALID_JSON}",
        f"{VALID_JSON}\nThis is the result.",
    ],
    ids=["leading-text", "trailing-text"],
)
def test_text_outside_json_object_is_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_json_object(value)


@pytest.mark.unit
def test_invalid_json_is_classified_at_root() -> None:
    value = '{"accepted": true'
    with pytest.raises(ValueError) as captured:
        validate_structured_output(StrictPayload, value)
    diagnostic = build_output_diagnostic(
        role=AgentRole.COORDINATOR,
        model_name="gemini-test",
        schema=StrictPayload,
        value=value,
        error=captured.value,
        validation_attempts=1,
        native_output_schema=True,
    )
    assert diagnostic.error_types == ("json_invalid",)
    assert diagnostic.field_paths == ("$",)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected_type", "expected_path"),
    [
        (
            '{"accepted":true,"state":"accepted"}',
            "missing",
            "$.count",
        ),
        (
            '{"accepted":true,"state":"unknown","count":2}',
            "enum",
            "$.state",
        ),
        (
            '{"accepted":[],"state":"accepted","count":2}',
            "bool_type",
            "$.accepted",
        ),
        (
            '{"accepted":true,"state":"accepted","count":2,"extra":1}',
            "extra_forbidden",
            "$.extra",
        ),
    ],
    ids=["missing-field", "invalid-enum", "wrong-type", "extra-field"],
)
def test_pydantic_contract_errors_are_classified(
    value: str,
    expected_type: str,
    expected_path: str,
) -> None:
    with pytest.raises(ValidationError) as captured:
        validate_structured_output(StrictPayload, value)
    diagnostic = build_output_diagnostic(
        role=AgentRole.COORDINATOR,
        model_name="gemini-test",
        schema=StrictPayload,
        value=value,
        error=captured.value,
        validation_attempts=1,
        native_output_schema=True,
    )
    assert expected_type in diagnostic.error_types
    assert expected_path in diagnostic.field_paths


@pytest.mark.unit
def test_diagnostic_preview_is_redacted_bounded_and_never_raw() -> None:
    secret = "phase-five-canary-secret-never-real"
    value = f'{{"accepted":"{secret}","state":"accepted","count":2}}'
    with pytest.raises(ValidationError) as captured:
        validate_structured_output(StrictPayload, value)
    diagnostic = build_output_diagnostic(
        role=AgentRole.COORDINATOR,
        model_name="gemini-test",
        schema=StrictPayload,
        value=value,
        error=captured.value,
        validation_attempts=2,
        secrets=(secret,),
        native_output_schema=True,
    )
    rendered = diagnostic.model_dump_json()
    assert secret not in rendered
    assert "[REDACTED]" in diagnostic.response_preview
    assert len(diagnostic.response_preview) <= 240
    assert diagnostic.raw_response_stored is False


@pytest.mark.unit
def test_initial_and_repair_validation_failures_are_retained_separately() -> None:
    initial_value = {
        "accepted": True,
        "state": "unknown",
        "count": 2,
    }
    with pytest.raises(ValidationError) as initial_captured:
        validate_structured_output(StrictPayload, initial_value)
    initial = build_output_diagnostic(
        role=AgentRole.URBAN_PLANNER,
        model_name="gemini-offline-test",
        schema=StrictPayload,
        value=initial_value,
        error=initial_captured.value,
        validation_attempts=1,
        native_output_schema=True,
    )

    repair_value = "Die Planung wurde erfolgreich abgeschlossen."
    with pytest.raises(ValueError) as repair_captured:
        validate_structured_output(StrictPayload, repair_value)
    terminal = build_output_diagnostic(
        role=AgentRole.URBAN_PLANNER,
        model_name="gemini-offline-test",
        schema=StrictPayload,
        value=repair_value,
        error=repair_captured.value,
        validation_attempts=2,
        native_output_schema=True,
        previous=initial,
    )

    assert terminal.initial_validation_error is not None
    assert terminal.initial_validation_error.error_types == ("enum",)
    assert terminal.initial_validation_error.field_paths == ("$.state",)
    assert "unknown" in terminal.initial_validation_error.response_preview
    assert terminal.repair_validation_error is not None
    assert terminal.repair_validation_error.error_types == ("json_invalid",)
    assert terminal.repair_validation_error.field_paths == ("$",)
    assert "erfolgreich abgeschlossen" in terminal.repair_validation_error.response_preview
    assert terminal.error_types == ("json_invalid",)
    assert terminal.validation_attempts == 2
    assert terminal.repair_attempts == 1


@pytest.mark.unit
def test_json_unsupported_type_is_safely_classified_without_raw_response() -> None:
    diagnostic = classify_output_serialization_error(
        role=AgentRole.AUDITOR,
        schema=StrictPayload,
        error=TypeError("Object of type datetime is not JSON serializable"),
        field_path="$.nested.validation_timestamp",
    )

    assert diagnostic is not None
    assert diagnostic.error_code == "OUTPUT_SERIALIZATION_ERROR"
    assert diagnostic.agent_role == "auditor"
    assert diagnostic.expected_schema == "StrictPayload"
    assert diagnostic.unsupported_type == "datetime"
    assert diagnostic.field_path == "$.nested.validation_timestamp"
    assert diagnostic.raw_response_stored is False
    assert "Object of type" not in str(OutputSerializationError(diagnostic))


@pytest.mark.unit
def test_unrelated_type_error_is_not_reclassified() -> None:
    diagnostic = classify_output_serialization_error(
        role=AgentRole.AUDITOR,
        schema=StrictPayload,
        error=TypeError("unrelated internal type failure"),
    )
    assert diagnostic is None
