"""Input-alias and canonical synthetic scenario-ID separation."""

import pytest

from urban_green_digital_twin.mcp.tool_handlers import load_scenario_handler
from urban_green_digital_twin.mcp.tool_schemas import ScenarioInput


@pytest.mark.unit
def test_input_scenario_alias_resolves_without_replacing_tool_input() -> None:
    request = ScenarioInput(scenario_id="demo-city-square")
    response = load_scenario_handler(request)

    assert request.scenario_id == "demo-city-square"
    assert response.ok
    assert response.data is not None
    assert response.data["scenario_id"] == "demo-city-square-v1"
