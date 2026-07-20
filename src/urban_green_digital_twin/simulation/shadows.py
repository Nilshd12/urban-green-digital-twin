"""Shared deterministic building and tree shadow rasterization."""

from __future__ import annotations

import math

import numpy as np

from urban_green_digital_twin.domain.models import SimulationInput
from urban_green_digital_twin.simulation.weather import shadow_direction


def _shadow_length_cells(
    height_m: float,
    altitude_deg: float,
    cell_size_m: float,
    minimum_altitude_deg: float,
    maximum_length_m: float,
) -> int:
    altitude = math.radians(max(altitude_deg, minimum_altitude_deg))
    length_m = min(height_m / math.tan(altitude), maximum_length_m)
    return max(0, math.ceil(length_m / cell_size_m))


def _cast_line(
    target: np.ndarray,
    row: int,
    col: int,
    length_cells: int,
    direction: tuple[float, float],
    opacity: float,
) -> None:
    height, width = target.shape
    for step in range(1, length_cells + 1):
        shadow_row = round(row + direction[0] * step)
        shadow_col = round(col + direction[1] * step)
        if 0 <= shadow_row < height and 0 <= shadow_col < width:
            target[shadow_row, shadow_col] = max(target[shadow_row, shadow_col], opacity)


def calculate_shadow_fields(request: SimulationInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return combined, building and tree shadow fractions shaped ``(time,H,W)``."""
    scenario = request.scenario
    config = request.config
    time_count = len(request.weather.hours)
    shape = (time_count, scenario.height, scenario.width)
    building_fields = np.zeros(shape, dtype=np.float32)
    tree_fields = np.zeros(shape, dtype=np.float32)
    heights = np.asarray(scenario.building_height_m, dtype=np.float32)
    tree_catalog = {item.species: item for item in scenario.tree_species}
    trees = (*scenario.existing_trees, *request.additional_trees)

    for time_index, (direction_deg, altitude_deg) in enumerate(
        zip(request.weather.sun_direction_deg, request.weather.sun_altitude_deg, strict=True)
    ):
        direction = shadow_direction(direction_deg)
        building_target = building_fields[time_index]
        for row, col in np.argwhere(heights > 0):
            building_target[row, col] = 1.0
            length = _shadow_length_cells(
                float(heights[row, col]),
                altitude_deg,
                scenario.cell_size_m,
                config.min_sun_altitude_deg,
                config.max_shadow_length_m,
            )
            _cast_line(building_target, int(row), int(col), length, direction, 1.0)

        tree_target = tree_fields[time_index]
        for tree in trees:
            properties = tree_catalog[tree.species]
            length = _shadow_length_cells(
                properties.height_m,
                altitude_deg,
                scenario.cell_size_m,
                config.min_sun_altitude_deg,
                config.max_shadow_length_m,
            )
            center_row = tree.position.row + direction[0] * length * 0.55
            center_col = tree.position.col + direction[1] * length * 0.55
            radius = properties.canopy_radius_m / scenario.cell_size_m
            extent = math.ceil(radius)
            for row in range(
                max(0, int(center_row) - extent), min(scenario.height, int(center_row) + extent + 2)
            ):
                for col in range(
                    max(0, int(center_col) - extent),
                    min(scenario.width, int(center_col) + extent + 2),
                ):
                    if math.hypot(row - center_row, col - center_col) <= radius:
                        old = float(tree_target[row, col])
                        tree_target[row, col] = 1.0 - (1.0 - old) * (
                            1.0 - properties.canopy_density
                        )

    combined = 1.0 - (1.0 - building_fields) * (1.0 - tree_fields)
    return (
        np.clip(combined, 0.0, 1.0).astype(np.float32),
        building_fields.astype(np.float32),
        np.clip(tree_fields, 0.0, 1.0).astype(np.float32),
    )
