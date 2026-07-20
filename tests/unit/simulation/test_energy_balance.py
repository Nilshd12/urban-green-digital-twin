"""Small analytical tests for the explicit energy-balance terms."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from urban_green_digital_twin.domain import (
    MaterialType,
    SimulationConfig,
    SimulationInput,
    WeatherProfile,
)
from urban_green_digital_twin.domain.catalogs import default_material_catalog
from urban_green_digital_twin.simulation import (
    SimulationUnstableError,
    generate_weather,
    validate_stability,
)
from urban_green_digital_twin.simulation.arrays import PreparedArrays
from urban_green_digital_twin.simulation.backends.numpy_backend import NumpyBackend


def _arrays(initial: np.ndarray) -> PreparedArrays:
    shape = initial.shape
    zeros = np.zeros(shape, dtype=np.float32)
    return PreparedArrays(
        initial_temperature_c=initial.astype(np.float32),
        absorptivity=np.full(shape, 0.5, dtype=np.float32),
        heat_capacity_j_m2k=np.full(shape, 180_000, dtype=np.float32),
        neighbor_exchange_w_m2k=zeros.copy(),
        air_exchange_w_m2k=zeros.copy(),
        surface_evap_factor=zeros.copy(),
        tree_evap_factor=zeros.copy(),
        relevant_mask=np.ones(shape, dtype=bool),
        important_path_mask=np.ones(shape, dtype=bool),
    )


def _weather(solar: float) -> WeatherProfile:
    return WeatherProfile(
        hours=(8.0, 8.5),
        ambient_temperature_c=(25.0, 25.0),
        solar_intensity=(0.0, solar),
        sun_direction_deg=(120.0, 125.0),
        sun_altitude_deg=(20.0, 25.0),
    )


@pytest.mark.unit
def test_asphalt_warms_more_than_grass_under_comparable_conditions() -> None:
    arrays = _arrays(np.full((3, 3), 25.0, dtype=np.float32))
    catalog = {item.material: item for item in default_material_catalog()}
    absorption = arrays.absorptivity.copy()
    absorption[1, 1] = catalog[MaterialType.ASPHALT].absorptivity
    absorption[0, 0] = catalog[MaterialType.GRASS].absorptivity
    arrays = replace(arrays, absorptivity=absorption)
    result = NumpyBackend().simulate(
        arrays, _weather(1.0), np.zeros((2, 3, 3), dtype=np.float32), SimulationConfig()
    )
    assert result.temperatures_c[1, 1, 1] > result.temperatures_c[1, 0, 0]


@pytest.mark.unit
def test_higher_heat_capacity_reduces_temperature_change() -> None:
    arrays = _arrays(np.full((3, 3), 25.0, dtype=np.float32))
    low = replace(arrays, heat_capacity_j_m2k=np.full((3, 3), 90_000, dtype=np.float32))
    high = replace(arrays, heat_capacity_j_m2k=np.full((3, 3), 360_000, dtype=np.float32))
    shadows = np.zeros((2, 3, 3), dtype=np.float32)
    low_result = NumpyBackend().simulate(low, _weather(1.0), shadows, SimulationConfig())
    high_result = NumpyBackend().simulate(high, _weather(1.0), shadows, SimulationConfig())
    assert low_result.temperatures_c[1, 1, 1] > high_result.temperatures_c[1, 1, 1]


@pytest.mark.unit
def test_full_shadow_reduces_local_modeled_surface_temperature() -> None:
    arrays = _arrays(np.full((3, 3), 25.0, dtype=np.float32))
    unshaded = NumpyBackend().simulate(
        arrays, _weather(1.0), np.zeros((2, 3, 3), dtype=np.float32), SimulationConfig()
    )
    shaded = NumpyBackend().simulate(
        arrays, _weather(1.0), np.ones((2, 3, 3), dtype=np.float32), SimulationConfig()
    )
    assert shaded.temperatures_c[1, 1, 1] < unshaded.temperatures_c[1, 1, 1]


@pytest.mark.unit
def test_numerical_core_has_no_artificial_temperature_clamp() -> None:
    arrays = _arrays(np.full((3, 3), 25.0, dtype=np.float32))
    config = SimulationConfig(solar_peak_w_m2=20_000)
    result = NumpyBackend().simulate(
        arrays, _weather(1.0), np.zeros((2, 3, 3), dtype=np.float32), config
    )
    assert result.temperatures_c[1, 1, 1] > 100.0


@pytest.mark.unit
def test_four_neighbor_exchange_has_no_diagonal_or_wrap() -> None:
    initial = np.full((3, 3), 20.0, dtype=np.float32)
    initial[1, 1] = 30.0
    arrays = replace(
        _arrays(initial),
        neighbor_exchange_w_m2k=np.full((3, 3), 4.0, dtype=np.float32),
    )
    result = NumpyBackend().simulate(
        arrays, _weather(0.0), np.zeros((2, 3, 3), dtype=np.float32), SimulationConfig()
    )
    final = result.temperatures_c[1]
    assert final[1, 1] < initial[1, 1]
    assert final[0, 1] > initial[0, 1]
    assert final[0, 0] == initial[0, 0]
    assert np.isclose(final.sum(), initial.sum(), atol=1e-5)


@pytest.mark.unit
def test_unstable_timestep_is_rejected_before_execution(
    baseline_input: SimulationInput,
) -> None:
    config = SimulationConfig.model_validate(
        {**baseline_input.config.model_dump(), "timestep_minutes": 120}
    )
    request = SimulationInput(
        scenario=baseline_input.scenario,
        config=config,
        weather=generate_weather(config),
    )
    with pytest.raises(SimulationUnstableError, match="SIMULATION_UNSTABLE"):
        validate_stability(request)
