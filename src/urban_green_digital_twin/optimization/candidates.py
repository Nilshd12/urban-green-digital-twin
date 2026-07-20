"""Transparent deterministic candidate generation and diversity-aware preselection."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from urban_green_digital_twin.domain.models import (
    GridPosition,
    SimulationResult,
    TreePlacement,
    UrbanScenario,
)
from urban_green_digital_twin.optimization.constraints import validate_tree_layout
from urban_green_digital_twin.optimization.models import (
    CandidateCell,
    CandidateScore,
    OptimizationConfig,
    RejectedCandidate,
)

CANDIDATE_COMPONENT_WEIGHTS = {
    "local_temperature": 0.25,
    "heat_island_proximity": 0.20,
    "important_path_proximity": 0.20,
    "unshaded_potential": 0.10,
    "spatial_distribution": 0.10,
    "canopy_influence": 0.15,
}


def _normalized(value: float, lower: float, upper: float) -> float:
    if upper <= lower:
        return 0.5
    return max(0.0, min(1.0, (value - lower) / (upper - lower)))


def _nearest_distance_m(position: tuple[int, int], cells: np.ndarray, cell_size_m: float) -> float:
    if not cells.size:
        return math.inf
    delta = cells - np.asarray(position)
    return float(np.min(np.hypot(delta[:, 0], delta[:, 1])) * cell_size_m)


def _canopy_influence(
    scenario: UrbanScenario,
    position: tuple[int, int],
    radius_m: float,
    hot_mask: np.ndarray,
    path_mask: np.ndarray,
) -> float:
    radius_cells = radius_m / scenario.cell_size_m
    extent = math.ceil(radius_cells)
    row0, col0 = position
    relevant_count = hot_count = path_count = 0
    for row in range(max(0, row0 - extent), min(scenario.height, row0 + extent + 1)):
        for col in range(max(0, col0 - extent), min(scenario.width, col0 + extent + 1)):
            if math.hypot(row - row0, col - col0) <= radius_cells:
                relevant_count += 1
                hot_count += int(hot_mask[row, col])
                path_count += int(path_mask[row, col])
    if not relevant_count:
        return 0.0
    return min(1.0, (hot_count + 2.0 * path_count) / relevant_count)


def _seed_tiebreak(seed: int, row: int, col: int) -> int:
    digest = hashlib.sha256(f"{seed}:{row}:{col}".encode()).digest()
    return int.from_bytes(digest[:8])


def propose_candidate_cells(
    scenario: UrbanScenario,
    baseline: SimulationResult,
    config: OptimizationConfig,
) -> tuple[tuple[CandidateCell, ...], tuple[RejectedCandidate, ...]]:
    """Return at most the configured count of prechecked, reproducibly ordered cells."""
    hours = np.asarray(baseline.hours)
    afternoon = (hours >= 12.0) & (hours <= 18.0)
    temperature = np.mean(baseline.temperatures_c[afternoon], axis=0)
    shadow = np.mean(baseline.combined_shadow_fraction[afternoon], axis=0)
    peak_index = int(np.argmax([row.mean_temperature_c for row in baseline.metrics.time_series]))
    hot_mask = baseline.temperatures_c[peak_index] >= config.hot_threshold_c
    hot_cells = np.argwhere(hot_mask)
    path_mask = np.asarray(scenario.important_path_mask, dtype=bool)
    path_cells = np.argwhere(path_mask)
    existing_cells = np.asarray(
        [(tree.position.row, tree.position.col) for tree in scenario.existing_trees], dtype=float
    )
    plantable_cells = [
        (row, col)
        for row in range(scenario.height)
        for col in range(scenario.width)
        if scenario.plantable_mask[row][col]
        and all(
            (tree.position.row, tree.position.col) != (row, col) for tree in scenario.existing_trees
        )
    ]
    plantable_values = np.asarray([temperature[row, col] for row, col in plantable_cells])
    lower = float(np.min(plantable_values))
    upper = float(np.max(plantable_values))
    diagonal_m = math.hypot(scenario.height, scenario.width) * scenario.cell_size_m
    catalog = {item.species: item for item in scenario.tree_species}
    pool: list[CandidateCell] = []
    rejected: list[RejectedCandidate] = []
    for row, col in plantable_cells:
        position = GridPosition(row=row, col=col)
        valid_species = []
        violations = ()
        for species in config.allowed_species:
            tree = TreePlacement(
                tree_id=f"candidate-{row:02d}-{col:02d}", position=position, species=species
            )
            result = validate_tree_layout(scenario, (tree,), config)
            if result.valid:
                valid_species.append(species)
            else:
                violations = result.violations
        candidate_id = f"cell-{row:02d}-{col:02d}"
        if not valid_species:
            rejected.append(
                RejectedCandidate(
                    candidate_id=candidate_id,
                    position=position,
                    round_no=0,
                    reason_code="PRECHECK_CONSTRAINT",
                    reason_de="Keine erlaubte Baumart erfüllt an dieser Zelle alle Standortregeln.",
                    violations=violations,
                )
            )
            continue
        path_distance = _nearest_distance_m((row, col), path_cells, scenario.cell_size_m)
        heat_distance = _nearest_distance_m((row, col), hot_cells, scenario.cell_size_m)
        existing_distance = _nearest_distance_m((row, col), existing_cells, scenario.cell_size_m)
        local_component = _normalized(float(temperature[row, col]), lower, upper)
        heat_component = 1.0 / (1.0 + heat_distance / 10.0) if math.isfinite(heat_distance) else 0.0
        path_component = 1.0 / (1.0 + path_distance / 8.0) if math.isfinite(path_distance) else 0.0
        unshaded_component = 1.0 - float(shadow[row, col])
        distribution_component = min(1.0, existing_distance / (0.25 * diagonal_m))
        max_radius = max(catalog[species].canopy_radius_m for species in valid_species)
        influence_component = _canopy_influence(
            scenario, (row, col), max_radius, hot_mask, path_mask
        )
        components = {
            "local_temperature": local_component,
            "heat_island_proximity": heat_component,
            "important_path_proximity": path_component,
            "unshaded_potential": unshaded_component,
            "spatial_distribution": distribution_component,
            "canopy_influence": influence_component,
        }
        total = sum(CANDIDATE_COMPONENT_WEIGHTS[name] * value for name, value in components.items())
        pool.append(
            CandidateCell(
                candidate_id=candidate_id,
                position=position,
                allowed_species=tuple(valid_species),
                score=CandidateScore(**components, total=total),
                local_temperature_c=float(temperature[row, col]),
                distance_to_important_path_m=path_distance,
                existing_shadow_fraction=float(shadow[row, col]),
            )
        )

    selected: list[CandidateCell] = []
    remaining = list(pool)
    while remaining and len(selected) < config.max_candidates:
        best: CandidateCell | None = None
        best_key: tuple[float, float, int, int] | None = None
        for candidate in remaining:
            if selected:
                distance = min(
                    math.hypot(
                        candidate.position.row - other.position.row,
                        candidate.position.col - other.position.col,
                    )
                    * scenario.cell_size_m
                    for other in selected
                )
                diversity = min(1.0, distance / (0.20 * diagonal_m))
            else:
                diversity = candidate.score.spatial_distribution
            adjusted_total = 0.90 * candidate.score.total + 0.10 * diversity
            key = (
                adjusted_total,
                candidate.score.important_path_proximity,
                -_seed_tiebreak(config.seed, candidate.position.row, candidate.position.col),
                -(candidate.position.row * scenario.width + candidate.position.col),
            )
            if best_key is None or key > best_key:
                score = candidate.score.model_copy(
                    update={"spatial_distribution": diversity, "total": adjusted_total}
                )
                best = candidate.model_copy(update={"score": score})
                best_key = key
        assert best is not None
        selected.append(best)
        remaining = [item for item in remaining if item.candidate_id != best.candidate_id]
    return tuple(selected), tuple(rejected)
