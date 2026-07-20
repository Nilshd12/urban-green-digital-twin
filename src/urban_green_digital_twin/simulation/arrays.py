"""Adapt validated Pydantic contracts to contiguous float32 numerical arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from urban_green_digital_twin.domain.enums import MaterialType, TreeSpecies
from urban_green_digital_twin.domain.models import SimulationInput


@dataclass(frozen=True)
class PreparedArrays:
    """All arrays consumed by either numerical backend."""

    initial_temperature_c: np.ndarray
    absorptivity: np.ndarray
    heat_capacity_j_m2k: np.ndarray
    neighbor_exchange_w_m2k: np.ndarray
    air_exchange_w_m2k: np.ndarray
    surface_evap_factor: np.ndarray
    tree_evap_factor: np.ndarray
    relevant_mask: np.ndarray
    important_path_mask: np.ndarray


def prepare_arrays(request: SimulationInput) -> PreparedArrays:
    """Resolve catalog values and tree crown coverage into float32 grids."""
    scenario = request.scenario
    material_catalog = {item.material: item for item in scenario.material_properties}
    shape = (scenario.height, scenario.width)
    fields = {
        name: np.zeros(shape, dtype=np.float32)
        for name in (
            "absorptivity",
            "heat_capacity_j_m2k",
            "neighbor_exchange_w_m2k",
            "air_exchange_w_m2k",
            "surface_evap_factor",
            "initial_offset_c",
        )
    }
    for row in range(scenario.height):
        for col in range(scenario.width):
            properties = material_catalog[scenario.material_grid[row][col]]
            for name in fields:
                fields[name][row, col] = getattr(properties, name)

    tree_catalog = {item.species: item for item in scenario.tree_species}
    tree_evap = np.zeros(shape, dtype=np.float32)
    for tree in (*scenario.existing_trees, *request.additional_trees):
        properties = tree_catalog[tree.species]
        radius_cells = properties.canopy_radius_m / scenario.cell_size_m
        row0, col0 = tree.position.row, tree.position.col
        extent = int(np.ceil(radius_cells))
        for row in range(max(0, row0 - extent), min(scenario.height, row0 + extent + 1)):
            for col in range(max(0, col0 - extent), min(scenario.width, col0 + extent + 1)):
                distance = np.hypot(row - row0, col - col0)
                if distance <= radius_cells:
                    radial = max(0.0, 1.0 - 0.35 * distance / max(radius_cells, 1e-6))
                    contribution = properties.evapotranspiration_factor * radial
                    tree_evap[row, col] = min(1.0, tree_evap[row, col] + contribution)

    initial = np.float32(request.weather.ambient_temperature_c[0]) + fields["initial_offset_c"]
    return PreparedArrays(
        initial_temperature_c=np.asarray(initial, dtype=np.float32),
        absorptivity=fields["absorptivity"],
        heat_capacity_j_m2k=fields["heat_capacity_j_m2k"],
        neighbor_exchange_w_m2k=fields["neighbor_exchange_w_m2k"],
        air_exchange_w_m2k=fields["air_exchange_w_m2k"],
        surface_evap_factor=fields["surface_evap_factor"],
        tree_evap_factor=tree_evap,
        relevant_mask=np.asarray(scenario.relevant_outdoor_mask, dtype=bool),
        important_path_mask=np.asarray(scenario.important_path_mask, dtype=bool),
    )


def material_code_grid(request: SimulationInput) -> np.ndarray:
    """Return stable integer codes for optional diagnostics/tests."""
    codes = {material: index for index, material in enumerate(MaterialType)}
    return np.asarray(
        [[codes[value] for value in row] for row in request.scenario.material_grid],
        dtype=np.int16,
    )


def tree_species_code(species: TreeSpecies) -> int:
    """Return the stable enum-order code for one tree species."""
    return tuple(TreeSpecies).index(species)
