"""Transparent bounded objective function for valid simulated layouts."""

from __future__ import annotations

import math
from collections.abc import Sequence

from urban_green_digital_twin.domain.models import SimulationMetrics, TreePlacement, UrbanScenario
from urban_green_digital_twin.optimization.constraints import layout_cost
from urban_green_digital_twin.optimization.models import (
    ObjectiveBreakdown,
    ObjectiveComponent,
    OptimizationConfig,
)


def _bounded(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _component(
    name: str,
    baseline: float,
    layout: float,
    normalization: float,
    weight: float,
    unit: str,
    *,
    higher_is_better: bool = False,
) -> ObjectiveComponent:
    improvement = layout - baseline if higher_is_better else baseline - layout
    normalized = _bounded(improvement / normalization)
    return ObjectiveComponent(
        name=name,
        baseline_value=baseline,
        layout_value=layout,
        absolute_improvement=improvement,
        normalized_improvement=normalized,
        weight=weight,
        weighted_score=normalized * weight,
        unit=unit,
    )


def dispersion_index(
    scenario: UrbanScenario, layout: Sequence[TreePlacement]
) -> tuple[float, float]:
    """Return normalized average and minimum pairwise trunk distance."""
    if len(layout) < 2:
        return 0.0, 0.0
    distances = [
        math.hypot(
            left.position.row - right.position.row,
            left.position.col - right.position.col,
        )
        * scenario.cell_size_m
        for index, left in enumerate(layout)
        for right in layout[index + 1 :]
    ]
    diagonal = math.hypot(scenario.height, scenario.width) * scenario.cell_size_m
    return min(1.0, sum(distances) / len(distances) / diagonal), min(distances)


def calculate_objective(
    baseline: SimulationMetrics,
    layout_metrics: SimulationMetrics,
    scenario: UrbanScenario,
    layout: Sequence[TreePlacement],
    config: OptimizationConfig,
) -> ObjectiveBreakdown:
    """Calculate the four declared objectives and separately visible soft penalties."""
    weights = config.weights
    mean_component = _component(
        "mean_surface_temperature_12_18",
        baseline.mean_surface_temperature_12_18_c,
        layout_metrics.mean_surface_temperature_12_18_c,
        config.mean_normalization_k,
        weights.mean_temperature,
        "K",
    )
    p95_component = _component(
        "surface_temperature_p95",
        baseline.surface_temperature_p95_c,
        layout_metrics.surface_temperature_p95_c,
        config.p95_normalization_k,
        weights.p95_temperature,
        "K",
    )
    hot_component = _component(
        "maximum_hot_area",
        baseline.maximum_hot_area_m2,
        layout_metrics.maximum_hot_area_m2,
        config.hot_area_normalization_m2,
        weights.hot_area,
        "m²",
    )
    path_temperature = _bounded(
        (
            baseline.important_path_mean_surface_temperature_12_18_c
            - layout_metrics.important_path_mean_surface_temperature_12_18_c
        )
        / config.path_temperature_normalization_k
    )
    path_shade = _bounded(
        (
            layout_metrics.important_path_shade_fraction_12_18
            - baseline.important_path_shade_fraction_12_18
        )
        / config.path_shade_normalization_fraction
    )
    path_normalized = (path_temperature + path_shade) / 2.0
    baseline_path_utility = (
        -baseline.important_path_mean_surface_temperature_12_18_c
        / config.path_temperature_normalization_k
        + baseline.important_path_shade_fraction_12_18 / config.path_shade_normalization_fraction
    ) / 2.0
    layout_path_utility = baseline_path_utility + path_normalized
    path_component = ObjectiveComponent(
        name="important_paths",
        baseline_value=baseline_path_utility,
        layout_value=layout_path_utility,
        absolute_improvement=path_normalized,
        normalized_improvement=path_normalized,
        weight=weights.important_paths,
        weighted_score=path_normalized * weights.important_paths,
        unit="normalisierter Verbund aus Wegtemperatur und Wegschatten",
    )
    components = (mean_component, p95_component, hot_component, path_component)
    benefit = sum(item.weighted_score for item in components)
    dispersion, minimum_distance = dispersion_index(scenario, layout)
    concentration_penalty = max(0.0, 0.12 - dispersion) * 0.05 if len(layout) >= 2 else 0.0
    budget_ratio = layout_cost(layout, config) / config.budget_units
    cost_penalty = max(0.0, budget_ratio - 0.9) * 0.02
    similarity_penalty = 0.0
    if len(layout) > 1 and minimum_distance < config.min_new_tree_distance_m * 1.5:
        similarity_penalty = (
            1.0 - minimum_distance / (config.min_new_tree_distance_m * 1.5)
        ) * 0.01
    total_penalty = concentration_penalty + cost_penalty + similarity_penalty
    return ObjectiveBreakdown(
        components=components,
        weighted_benefit_score=_bounded(benefit),
        concentration_penalty=concentration_penalty,
        cost_efficiency_penalty=cost_penalty,
        similarity_penalty=similarity_penalty,
        total_soft_penalty=total_penalty,
        total_score=_bounded(benefit - total_penalty),
        path_temperature_component=path_temperature,
        path_shade_component=path_shade,
    )
