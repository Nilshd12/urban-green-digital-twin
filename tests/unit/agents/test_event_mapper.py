"""ADK event mapping keeps tool evidence and drops model internals."""

import pytest
from google.adk.events import Event as AdkEvent
from google.genai import types

from urban_green_digital_twin.agents.event_mapper import map_adk_event, redacted_adk_event


@pytest.mark.unit
def test_adk_function_call_maps_without_prompt_or_thinking_content() -> None:
    event = AdkEvent(
        id="adk-1",
        invocation_id="inv-1",
        author="urban_planner",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    text="private thinking should disappear",
                    function_call=types.FunctionCall(
                        id="call-1", name="propose_candidate_cells", args={"seed": 42}
                    ),
                )
            ],
        ),
    )
    raw = redacted_adk_event(event)
    mapped = map_adk_event(
        event,
        run_id="run",
        sequence_no=0,
        provider="live_gemini",
        session_id="session",
        workflow_phase="planning",
    )
    assert "thinking" not in str(raw)
    assert raw["function_calls"][0]["argument_names"] == ["seed"]
    assert mapped.tool_name == "propose_candidate_cells"
    assert mapped.function_call_id == "call-1"
