"""Redacted mapping of Google ADK events into the canonical RunEvent stream."""

from __future__ import annotations

from typing import Any

from google.adk.events import Event as AdkEvent

from urban_green_digital_twin.events import EventStatus, EventType, RunEvent


def redacted_adk_event(event: AdkEvent) -> dict[str, Any]:
    """Keep correlation and tool lifecycle only; drop text, prompts and thinking."""
    calls = event.get_function_calls()
    responses = event.get_function_responses()
    return {
        "id": event.id,
        "invocation_id": event.invocation_id,
        "author": event.author,
        "timestamp": event.timestamp,
        "function_calls": [
            {"id": call.id, "name": call.name, "argument_names": sorted((call.args or {}).keys())}
            for call in calls
        ],
        "function_responses": [
            {
                "id": response.id,
                "name": response.name,
                "has_response": response.response is not None,
            }
            for response in responses
        ],
        "error_code": event.error_code,
        "has_structured_output": event.output is not None,
        "partial": event.partial,
    }


def map_adk_event(
    event: AdkEvent,
    *,
    run_id: str,
    sequence_no: int,
    provider: str,
    session_id: str,
    workflow_phase: str,
) -> RunEvent:
    """Project one real ADK runner event without exposing model text."""
    calls = event.get_function_calls()
    responses = event.get_function_responses()
    if calls:
        event_type = EventType.TOOL_CALL_STARTED
        tool_name = calls[0].name
        function_call_id = calls[0].id
        summary = f"ADK fordert Werkzeug {tool_name} an"
    elif responses:
        event_type = EventType.TOOL_CALL_FINISHED
        tool_name = responses[0].name
        function_call_id = responses[0].id
        summary = f"ADK erhielt Werkzeugantwort für {tool_name}"
    else:
        event_type = EventType.AGENT_RESPONSE_RECEIVED
        tool_name = None
        function_call_id = None
        summary = f"ADK-Ereignis von {event.author} empfangen"
    status = EventStatus.FAILED if event.error_code else EventStatus.RUNNING
    values: dict[str, object] = {
        "run_id": run_id,
        "sequence_no": sequence_no,
        "agent_name": event.author
        if event.author in {"coordinator", "urban_planner", "auditor", "climate_analyst"}
        else "system",
        "event_type": event_type,
        "status": status,
        "task_summary": summary,
        "tool_name": tool_name,
        "provider": provider,
        "session_id": session_id,
        "invocation_id": event.invocation_id,
        "workflow_phase": workflow_phase,
        "adk_event_id": event.id,
        "function_call_id": function_call_id,
    }
    if event.error_code:
        values["error"] = {
            "code": event.error_code,
            "message": "ADK-Ausführung fehlgeschlagen; Details wurden redigiert.",
            "retryable": False,
        }
    return RunEvent.model_validate(values)
