"""Shared synthetic fixtures."""

from pathlib import Path

import pytest

from urban_green_digital_twin.domain.models import SimulationInput, UrbanScenario
from urban_green_digital_twin.scenarios import load_scenario
from urban_green_digital_twin.simulation import generate_weather


@pytest.fixture(scope="session")
def demo_scenario() -> UrbanScenario:
    return load_scenario(Path("data/scenarios/demo_city_square.json"))


@pytest.fixture(scope="session")
def baseline_input(demo_scenario: UrbanScenario) -> SimulationInput:
    config = demo_scenario.default_config
    return SimulationInput(
        scenario=demo_scenario,
        config=config,
        weather=generate_weather(config),
    )
