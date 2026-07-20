"""ADK construction test that never starts an agent or model request."""

from __future__ import annotations

import pytest

from urban_green_digital_twin.diagnostics import construct_adk_agent


@pytest.mark.unit
def test_adk_agent_retains_model_description_and_local_tool() -> None:
    result = construct_adk_agent("gemini-3.5-flash")

    assert result["agent_name"] == "compatibility_probe"
    assert result["model"] == "gemini-3.5-flash"
    assert result["tools"] == ["diagnostic_echo"]
    assert result["executed"] is False
