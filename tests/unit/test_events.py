"""Unit tests for the canonical event model, redaction and sinks."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.events import (
    CompositeEventSink,
    EventError,
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)


def _event(**overrides: object) -> RunEvent:
    values: dict[str, object] = {
        "run_id": "run-test",
        "agent_name": "system",
        "event_type": EventType.ARTIFACT_CREATED,
        "status": EventStatus.SUCCEEDED,
        "task_summary": "Grünfläche geprüft",
    }
    values.update(overrides)
    return RunEvent.model_validate(values)


@pytest.mark.unit
def test_event_requires_timezone_aware_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        _event(timestamp=datetime(2026, 1, 1))


@pytest.mark.unit
def test_failed_event_requires_structured_error() -> None:
    with pytest.raises(ValidationError, match="structured error"):
        _event(status=EventStatus.FAILED)


@pytest.mark.unit
def test_jsonl_roundtrip_preserves_utf8_multiple_events_and_parent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "events.jsonl"
    parent = _event(task_summary="Erstes Ereignis")
    child = _event(
        event_type=EventType.TOOL_CALL_FINISHED,
        tool_name="health_check",
        task_summary="Zweites Ereignis mit Umlauten: äöü",
        parent_event_id=parent.event_id,
        duration_ms=12,
    )
    sink = JsonlEventSink(path)

    sink.emit(parent)
    sink.emit(child)

    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    decoded = [RunEvent.model_validate_json(line) for line in lines]
    assert len(decoded) == 2
    assert decoded[1].parent_event_id == parent.event_id
    assert "äöü" in raw


@pytest.mark.unit
def test_error_event_roundtrip(tmp_path: Path) -> None:
    event = _event(
        status=EventStatus.FAILED,
        event_type=EventType.RUN_FAILED,
        error=EventError(code="DIAGNOSTIC_FAILURE", message="Technischer Fehler", retryable=False),
    )
    path = tmp_path / "events.jsonl"

    JsonlEventSink(path).emit(event)

    decoded = RunEvent.model_validate_json(path.read_text(encoding="utf-8"))
    assert decoded.error is not None
    assert decoded.error.code == "DIAGNOSTIC_FAILURE"


@pytest.mark.unit
def test_sensitive_values_are_redacted_from_both_sinks(tmp_path: Path) -> None:
    secret = "phase-one-canary-secret-never-real"
    event = _event(
        task_summary=f"Never print {secret}",
        tool_input_summary={
            "GOOGLE_API_KEY": secret,
            "nested": {"authorization": f"Bearer {secret}", "safe": "visible"},
        },
    )
    terminal = io.StringIO()
    path = tmp_path / "events.jsonl"
    sink = CompositeEventSink(
        [TerminalEventSink(terminal, [secret]), JsonlEventSink(path, [secret])]
    )

    sink.emit(event)

    outputs = terminal.getvalue() + path.read_text(encoding="utf-8")
    assert secret not in outputs
    assert "[REDACTED]" in outputs
    assert "visible" in path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_composite_uses_identical_event_id_in_all_sinks(tmp_path: Path) -> None:
    event = _event()
    terminal = io.StringIO()
    path = tmp_path / "events.jsonl"

    CompositeEventSink([TerminalEventSink(terminal), JsonlEventSink(path)]).emit(event)

    terminal_id = str(event.event_id)
    json_id = json.loads(path.read_text(encoding="utf-8"))["event_id"]
    assert terminal_id in terminal.getvalue()
    assert json_id == terminal_id


@pytest.mark.unit
def test_parent_event_cannot_reference_itself() -> None:
    event_id = uuid4()
    with pytest.raises(ValidationError, match="must differ"):
        _event(event_id=event_id, parent_event_id=event_id)
