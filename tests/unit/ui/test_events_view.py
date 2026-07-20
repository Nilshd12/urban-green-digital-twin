"""UI event projection and privacy tests."""

from __future__ import annotations

import pytest

from urban_green_digital_twin.events import EventError, EventStatus, EventType, RunEvent
from urban_green_digital_twin.ui.components.events_view import format_event


@pytest.mark.unit
def test_log_004_real_event_is_redacted_and_private_path_is_hidden() -> None:
    """LOG-004/UI-007: rendered events contain neither secrets nor private paths."""
    secret = "AIza" + "TEST_CANARY_NEVER_REAL_1234567890"
    private_path = "C:\\Users" + "\\synthetic-user\\run\\metrics.json"
    event = RunEvent(
        run_id="ui-test",
        agent_name="simulation_engine",
        event_type=EventType.SIMULATION_PROGRESS,
        status=EventStatus.SUCCEEDED,
        task_summary=f"Artefakt {private_path} geschrieben",
        tool_input_summary={"GOOGLE_API_KEY": secret},
        duration_ms=12,
        metadata={"component": "simulation_service"},
    )
    row = format_event(event)
    combined = row.summary + row.details_json
    assert secret not in combined
    assert private_path not in combined
    assert "[REDACTED]" in row.details_json
    assert row.actor == "simulation_engine"
    assert row.duration == "12 ms"


@pytest.mark.unit
def test_ui_009_failed_event_has_understandable_error_projection() -> None:
    """UI-009: a failed event retains code/status and a safe message."""
    event = RunEvent(
        run_id="ui-test",
        agent_name="simulation_engine",
        event_type=EventType.RUN_FAILED,
        status=EventStatus.FAILED,
        error=EventError(code="SIMULATION_FAILED", message="JAX-Ausführung fehlgeschlagen"),
    )
    row = format_event(event)
    assert row.status == "failed"
    assert row.error == "JAX-Ausführung fehlgeschlagen"
    assert "SIMULATION_FAILED" in row.details_json
