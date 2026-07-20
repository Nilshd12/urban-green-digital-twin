"""UI-003/004/005: pure Plotly data, orientation and comparison tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from urban_green_digital_twin.domain import SimulationBackend, SimulationConfig, SimulationInput
from urban_green_digital_twin.scenarios import load_tree_layout
from urban_green_digital_twin.simulation import run_simulation
from urban_green_digital_twin.visualization.charts import build_day_chart
from urban_green_digital_twin.visualization.comparison import (
    build_difference_figure,
    calculate_metric_deltas,
    difference_array,
)
from urban_green_digital_twin.visualization.map_layers import (
    axis_centers,
    build_map_figure,
    map_mask,
    material_codes,
)
from urban_green_digital_twin.visualization.temperature import shared_temperature_range
from urban_green_digital_twin.visualization.trees import tree_position_m


@pytest.fixture(scope="module")
def comparison_results(baseline_input: SimulationInput):
    config = SimulationConfig.model_validate(
        {**baseline_input.config.model_dump(), "backend": SimulationBackend.NUMPY}
    )
    request = baseline_input.model_copy(update={"config": config})
    baseline = run_simulation(request)
    trees = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    layout = run_simulation(
        request.model_copy(update={"additional_trees": trees, "layout_id": "example"}),
        baseline.temperatures_c,
    )
    return baseline, layout, trees


@pytest.mark.unit
def test_ui_003_raster_orientation_and_axes_are_not_transposed(
    baseline_input: SimulationInput,
) -> None:
    """UI-003: row/column orientation remains explicit and metre-scaled."""
    scenario = baseline_input.scenario
    x_m, y_m = axis_centers(scenario)
    codes = material_codes(scenario)
    assert (len(x_m), len(y_m)) == (scenario.width, scenario.height)
    assert (x_m[0], y_m[0]) == (1.0, 1.0)
    assert x_m[-1] == y_m[-1] == 95.0
    assert codes[0, 0] != codes[4, 4]
    assert scenario.material_grid[0][0].value == "ASPHALT"
    assert scenario.material_grid[4][4].value == "BUILDING"


@pytest.mark.unit
def test_ui_003_all_map_masks_keep_scenario_shape(baseline_input: SimulationInput) -> None:
    """UI-003: every selectable overlay matches the validated raster."""
    for name in (
        "important_paths",
        "normal_paths",
        "plantable",
        "utilities",
        "restricted",
        "buildings",
    ):
        assert map_mask(baseline_input.scenario, name).shape == (48, 48)


@pytest.mark.unit
def test_ui_004_shared_color_range_uses_both_results_and_is_robust() -> None:
    """UI-004: comparison colors use one robust, non-frame-specific range."""
    baseline = np.arange(100, dtype=np.float32).reshape(10, 10)
    layout = baseline - 2
    layout[-1, -1] = 1_000
    lower, upper = shared_temperature_range(baseline, layout)
    combined = np.concatenate((baseline.ravel(), layout.ravel()))
    assert lower == pytest.approx(np.percentile(combined, 2))
    assert upper == pytest.approx(np.percentile(combined, 98))
    assert upper < 1_000
    assert lower < upper


@pytest.mark.unit
def test_ui_004_difference_is_layout_minus_baseline_and_cooling_is_negative(
    baseline_input: SimulationInput, comparison_results
) -> None:
    """UI-004: difference semantics and symmetric color limits are unambiguous."""
    baseline, layout, _ = comparison_results
    difference = difference_array(baseline, layout)
    cooling_cell = np.unravel_index(
        np.argmax(baseline.temperatures_c - layout.temperatures_c), difference.shape
    )
    assert difference[cooling_cell] < 0
    figure = build_difference_figure(
        baseline_input.scenario, baseline, layout, time_index=10, animate=True
    )
    assert figure.data[0].zmin == -figure.data[0].zmax
    assert len(figure.frames) == 25


@pytest.mark.unit
def test_ui_003_tree_positions_convert_to_cell_center_metres(
    baseline_input: SimulationInput,
) -> None:
    """UI-003: tree row/column conversion is neither mirrored nor transposed."""
    tree = baseline_input.scenario.existing_trees[0]
    assert tree_position_m(tree, 2.0) == (13.0, 33.0)


@pytest.mark.unit
def test_ui_003_map_contains_animation_overlays_and_distinct_tree_traces(
    baseline_input: SimulationInput, comparison_results
) -> None:
    """UI-003/005: map layers and all calculated timestamps are constructible."""
    baseline, layout, trees = comparison_results
    color_range = shared_temperature_range(baseline.temperatures_c, layout.temperatures_c)
    figure = build_map_figure(
        baseline_input.scenario,
        layout,
        trees,
        mode="temperature",
        time_index=18,
        overlays=("important_paths", "utilities", "restricted", "buildings", "trees"),
        color_range=color_range,
    )
    assert len(figure.frames) == 25
    assert figure.data[0].zmin == color_range[0]
    assert figure.data[0].zmax == color_range[1]
    names = {trace.name for trace in figure.data}
    assert {"Bestandsbäume", "Zusätzliche Bäume", "Wichtige Fußwege"} <= names
    assert figure.layout.yaxis.autorange != "reversed"


@pytest.mark.unit
def test_ui_004_metric_deltas_match_simulation_metrics_and_show_maximum(
    comparison_results,
) -> None:
    """UI-004: visible deltas match metrics and retain an unchanged maximum."""
    baseline, layout, _ = comparison_results
    delta = calculate_metric_deltas(baseline.metrics, layout.metrics)
    assert delta.mean_c == pytest.approx(
        layout.metrics.daily_mean_temperature_c - baseline.metrics.daily_mean_temperature_c
    )
    assert delta.maximum_c == pytest.approx(0.0)
    assert delta.hot_area_m2 < 0


@pytest.mark.unit
def test_ui_005_day_chart_contains_temperature_p95_path_and_shadow_series(
    baseline_input: SimulationInput, comparison_results
) -> None:
    """UI-005: diagram data covers both scenarios without recomputation per frame."""
    baseline, layout, _ = comparison_results
    figure = build_day_chart(
        baseline_input.scenario,
        [("Baseline", baseline), ("Layout", layout)],
        selected_hour=17.0,
    )
    assert len(figure.data) == 8
    assert all(len(trace.x) == 25 for trace in figure.data)
