"""Domain, catalog, source-data and validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.domain import (
    MaterialProperties,
    MaterialType,
    SimulationInput,
    TreeSpecies,
    UrbanScenario,
)
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout
from urban_green_digital_twin.simulation import generate_weather


@pytest.mark.unit
def test_required_enums_and_catalog_ranges(demo_scenario: UrbanScenario) -> None:
    assert set(MaterialType) == {
        MaterialType.BUILDING,
        MaterialType.ASPHALT,
        MaterialType.PAVING,
        MaterialType.GRASS,
        MaterialType.PLANTING_AREA,
        MaterialType.SOIL,
    }
    assert set(TreeSpecies) == {TreeSpecies.SMALL, TreeSpecies.MEDIUM, TreeSpecies.LARGE}
    assert all(0 <= item.absorptivity <= 1 for item in demo_scenario.material_properties)
    assert all(item.heat_capacity_j_m2k > 0 for item in demo_scenario.material_properties)
    radii = {item.species: item.canopy_radius_m for item in demo_scenario.tree_species}
    assert radii[TreeSpecies.SMALL] < radii[TreeSpecies.MEDIUM] < radii[TreeSpecies.LARGE]


@pytest.mark.unit
def test_invalid_material_parameters_are_rejected() -> None:
    with pytest.raises(ValidationError):
        MaterialProperties(
            material=MaterialType.ASPHALT,
            display_name="invalid",
            absorptivity=1.2,
            heat_capacity_j_m2k=-1,
            neighbor_exchange_w_m2k=1,
            air_exchange_w_m2k=1,
            surface_evap_factor=0,
            initial_offset_c=0,
        )


@pytest.mark.unit
def test_demo_scenario_has_expected_shape_layers_and_design(demo_scenario: UrbanScenario) -> None:
    assert (demo_scenario.height, demo_scenario.width, demo_scenario.cell_size_m) == (48, 48, 2.0)
    assert demo_scenario.name == "Demo City Square"
    assert demo_scenario.synthetic is True
    layers = (
        demo_scenario.material_grid,
        demo_scenario.important_path_mask,
        demo_scenario.normal_path_mask,
        demo_scenario.plantable_mask,
        demo_scenario.utility_protection_mask,
        demo_scenario.restricted_mask,
        demo_scenario.relevant_outdoor_mask,
        demo_scenario.building_height_m,
    )
    assert all(len(layer) == 48 and all(len(row) == 48 for row in layer) for layer in layers)
    assert any(any(row) for row in demo_scenario.important_path_mask)
    assert any(any(row) for row in demo_scenario.utility_protection_mask)
    assert any(any(row) for row in demo_scenario.restricted_mask)
    assert len(demo_scenario.existing_trees) == 4
    assert demo_scenario.default_config.step_count == 25


@pytest.mark.unit
def test_fixed_six_tree_layout_is_valid_without_optimization(demo_scenario: UrbanScenario) -> None:
    layout = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    request = SimulationInput(
        scenario=demo_scenario,
        additional_trees=layout,
        config=demo_scenario.default_config,
        weather=generate_weather(demo_scenario.default_config),
    )
    assert len(request.additional_trees) == 6
    assert all(
        demo_scenario.plantable_mask[tree.position.row][tree.position.col]
        for tree in request.additional_trees
    )
    for tree in request.additional_trees:
        row, col = tree.position.row, tree.position.col
        assert not demo_scenario.important_path_mask[row][col]
        assert not demo_scenario.normal_path_mask[row][col]
        assert not demo_scenario.utility_protection_mask[row][col]
        assert not demo_scenario.restricted_mask[row][col]
        assert demo_scenario.material_grid[row][col] is not MaterialType.BUILDING


@pytest.mark.unit
def test_overlapping_primary_regions_are_rejected(tmp_path: Path) -> None:
    payload = json.loads(Path("data/scenarios/demo_city_square.json").read_text(encoding="utf-8"))
    payload["material_regions"].append(
        {"row_start": 0, "row_end": 2, "col_start": 0, "col_end": 2, "material": "SOIL"}
    )
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="must not overlap"):
        load_scenario(path)
