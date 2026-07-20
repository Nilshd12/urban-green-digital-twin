"""JAX/NumPy parity, reproducibility, effect and metric tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from urban_green_digital_twin.domain import SimulationBackend, SimulationConfig, SimulationInput
from urban_green_digital_twin.scenarios import load_tree_layout
from urban_green_digital_twin.simulation import run_simulation
from urban_green_digital_twin.simulation.metrics import calculate_metrics


@pytest.fixture(scope="module")
def jax_baseline(baseline_input: SimulationInput):
    return run_simulation(baseline_input)


@pytest.mark.unit
def test_full_jax_day_is_finite_float32_reproducible(
    baseline_input: SimulationInput, jax_baseline
) -> None:
    repeated = run_simulation(baseline_input)
    assert jax_baseline.temperatures_c.shape == (25, 48, 48)
    assert jax_baseline.temperatures_c.dtype == np.float32
    assert np.isfinite(jax_baseline.temperatures_c).all()
    assert np.array_equal(jax_baseline.temperatures_c, repeated.temperatures_c)
    assert jax_baseline.backend is SimulationBackend.JAX


@pytest.mark.unit
def test_jax_and_independent_numpy_reference_agree(
    baseline_input: SimulationInput, jax_baseline
) -> None:
    config = SimulationConfig.model_validate(
        {**baseline_input.config.model_dump(), "backend": SimulationBackend.NUMPY}
    )
    request = baseline_input.model_copy(update={"config": config})
    numpy_result = run_simulation(request)
    np.testing.assert_allclose(
        jax_baseline.temperatures_c, numpy_result.temperatures_c, atol=2e-5, rtol=2e-5
    )
    assert numpy_result.backend is SimulationBackend.NUMPY
    assert numpy_result.device == "numpy-cpu"


@pytest.mark.unit
def test_fixed_layout_cools_relative_to_baseline(
    baseline_input: SimulationInput, jax_baseline
) -> None:
    layout = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    request = baseline_input.model_copy(update={"additional_trees": layout})
    result = run_simulation(request, jax_baseline.temperatures_c)
    assert result.metrics.added_tree_count == 6
    assert result.metrics.average_cooling_effect_c > 0
    assert result.metrics.maximum_cooling_effect_c <= 12.0
    assert result.metrics.cooling_effect_p95_c > 0
    assert result.metrics.mean_cooling_in_influenced_cells_c > 0
    assert result.metrics.maximum_cooling_effect_c > result.metrics.average_cooling_effect_c
    assert result.metrics.daily_mean_temperature_c < jax_baseline.metrics.daily_mean_temperature_c
    assert (
        result.metrics.important_path_shade_fraction_12_18
        > jax_baseline.metrics.important_path_shade_fraction_12_18
    )
    assert (
        result.metrics.maximum_hot_area_m2 < jax_baseline.metrics.maximum_hot_area_m2
        or result.metrics.surface_temperature_p95_c < jax_baseline.metrics.surface_temperature_p95_c
        or result.metrics.important_path_mean_surface_temperature_12_18_c
        < jax_baseline.metrics.important_path_mean_surface_temperature_12_18_c
    )


@pytest.mark.unit
def test_metrics_exclude_buildings_and_cover_every_timestamp(jax_baseline) -> None:
    metrics = jax_baseline.metrics
    assert len(metrics.time_series) == 25
    assert 8.0 <= metrics.peak_mean_hour <= 20.0
    assert (
        metrics.daily_min_temperature_c
        <= metrics.daily_mean_temperature_c
        <= metrics.daily_max_temperature_c
    )
    assert all(0 <= row.hot_area_fraction <= 1 for row in metrics.time_series)
    assert all(0 <= row.important_path_shade_fraction <= 1 for row in metrics.time_series)


@pytest.mark.unit
def test_robust_percentile_area_and_afternoon_metrics_are_exact(
    baseline_input: SimulationInput,
) -> None:
    shape = (25, 48, 48)
    temperatures = np.stack(
        [np.full((48, 48), 25.0 + index, dtype=np.float32) for index in range(25)]
    )
    relevant = np.asarray(baseline_input.scenario.relevant_outdoor_mask, dtype=bool)
    temperatures[:, ~relevant] = 999.0
    shadows = np.zeros(shape, dtype=np.float32)
    comparison = temperatures.copy()
    comparison[:, relevant] += 1.0
    influenced = np.zeros((48, 48), dtype=bool)
    influenced[0, 0] = True
    metrics = calculate_metrics(baseline_input, temperatures, shadows, comparison, influenced)
    values = temperatures[:, relevant]
    hours = np.asarray(baseline_input.weather.hours)
    afternoon = (hours >= 12) & (hours <= 18)
    assert metrics.daily_max_temperature_c == 49.0
    assert metrics.surface_temperature_p95_c == pytest.approx(np.percentile(values, 95))
    assert metrics.surface_temperature_p99_c == pytest.approx(np.percentile(values, 99))
    assert metrics.mean_surface_temperature_12_18_c == pytest.approx(
        np.mean(temperatures[afternoon][:, relevant])
    )
    expected_hot_cells = np.count_nonzero(temperatures[-1][relevant] >= 50.0)
    assert metrics.maximum_hot_area_m2 == expected_hot_cells * 4.0
    assert metrics.cooling_effect_p95_c == pytest.approx(1.0)
    assert metrics.mean_cooling_in_influenced_cells_c == pytest.approx(1.0)


@pytest.mark.unit
def test_seed_does_not_change_deterministic_kernel(
    baseline_input: SimulationInput, jax_baseline
) -> None:
    config = SimulationConfig.model_validate({**baseline_input.config.model_dump(), "seed": 99})
    changed = run_simulation(baseline_input.model_copy(update={"config": config}))
    assert np.array_equal(jax_baseline.temperatures_c, changed.temperatures_c)
