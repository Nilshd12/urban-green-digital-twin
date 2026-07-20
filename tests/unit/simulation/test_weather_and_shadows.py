"""Deterministic weather and no-wrap shadow tests."""

from __future__ import annotations

import numpy as np
import pytest

from urban_green_digital_twin.domain import GridPosition, TreePlacement, TreeSpecies
from urban_green_digital_twin.domain.models import SimulationInput, UrbanScenario
from urban_green_digital_twin.simulation import generate_weather
from urban_green_digital_twin.simulation.shadows import calculate_shadow_fields


@pytest.mark.unit
def test_weather_is_inclusive_deterministic_and_plausibly_shaped(
    demo_scenario: UrbanScenario,
) -> None:
    first = generate_weather(demo_scenario.default_config)
    second = generate_weather(demo_scenario.default_config)
    assert first == second
    assert first.hours[0] == 8.0 and first.hours[-1] == 20.0 and len(first.hours) == 25
    assert all(0 <= value <= 1 for value in first.solar_intensity)
    assert first.solar_intensity[10] > first.solar_intensity[0]
    assert first.ambient_temperature_c[0] < max(first.ambient_temperature_c)
    assert first.sun_altitude_deg[10] > first.sun_altitude_deg[0]


@pytest.mark.unit
def test_shadow_fields_are_bounded_repeatable_and_do_not_wrap(
    baseline_input: SimulationInput,
) -> None:
    first = calculate_shadow_fields(baseline_input)
    second = calculate_shadow_fields(baseline_input)
    for left, right in zip(first, second, strict=True):
        assert left.shape == (25, 48, 48)
        assert np.array_equal(left, right)
        assert float(left.min()) >= 0 and float(left.max()) <= 1
    # A source near one side may never reappear by toroidal indexing on the opposite side.
    assert not np.shares_memory(first[0][:, 0], first[0][:, -1])


@pytest.mark.unit
def test_higher_building_casts_at_least_as_much_shadow(baseline_input: SimulationInput) -> None:
    payload = baseline_input.scenario.model_dump(mode="python")
    low_heights = [list(row) for row in baseline_input.scenario.building_height_m]
    high_heights = [list(row) for row in baseline_input.scenario.building_height_m]
    materials = [[value for value in row] for row in baseline_input.scenario.material_grid]
    relevant = [list(row) for row in baseline_input.scenario.relevant_outdoor_mask]
    low_heights[4][4] = 4.0
    high_heights[4][4] = 30.0
    payload.update(
        material_grid=materials, relevant_outdoor_mask=relevant, building_height_m=low_heights
    )
    low_scenario = UrbanScenario.model_validate(payload)
    payload["building_height_m"] = high_heights
    high_scenario = UrbanScenario.model_validate(payload)
    low = baseline_input.model_copy(update={"scenario": low_scenario})
    high = baseline_input.model_copy(update={"scenario": high_scenario})
    low_shadow = calculate_shadow_fields(low)[1][0]
    high_shadow = calculate_shadow_fields(high)[1][0]
    assert np.count_nonzero(high_shadow) >= np.count_nonzero(low_shadow)


@pytest.mark.unit
def test_larger_tree_class_casts_at_least_as_much_tree_shadow(
    baseline_input: SimulationInput,
) -> None:
    position = GridPosition(row=8, col=18)
    small = baseline_input.model_copy(
        update={
            "additional_trees": (
                TreePlacement(tree_id="isolated", position=position, species=TreeSpecies.SMALL),
            )
        }
    )
    large = baseline_input.model_copy(
        update={
            "additional_trees": (
                TreePlacement(tree_id="isolated", position=position, species=TreeSpecies.LARGE),
            )
        }
    )
    small_shadow = calculate_shadow_fields(small)[2]
    large_shadow = calculate_shadow_fields(large)[2]
    assert np.count_nonzero(large_shadow) >= np.count_nonzero(small_shadow)
