"""Independent explicit NumPy reference backend; never an automatic fallback."""

from __future__ import annotations

import time

import numpy as np

from urban_green_digital_twin.domain.models import SimulationConfig, WeatherProfile
from urban_green_digital_twin.simulation.arrays import PreparedArrays
from urban_green_digital_twin.simulation.backends.base import BackendResult


def _laplacian_no_wrap(temperature: np.ndarray) -> np.ndarray:
    padded = np.pad(temperature, 1, mode="edge")
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - np.float32(4.0) * temperature
    )


class NumpyBackend:
    """Straightforward float32 loop implementing the documented equations."""

    def simulate(
        self,
        arrays: PreparedArrays,
        weather: WeatherProfile,
        shadows: np.ndarray,
        config: SimulationConfig,
    ) -> BackendResult:
        started = time.perf_counter()
        temperature = arrays.initial_temperature_c.copy()
        outputs = [temperature.copy()]
        dt_seconds = np.float32(config.timestep_minutes * 60)
        solar = np.asarray(weather.solar_intensity, dtype=np.float32)
        ambient = np.asarray(weather.ambient_temperature_c, dtype=np.float32)
        setup_ms = (time.perf_counter() - started) * 1000
        execution_started = time.perf_counter()
        for index in range(1, len(weather.hours)):
            sunlight = solar[index] * (np.float32(1.0) - shadows[index])
            solar_flux = arrays.absorptivity * np.float32(config.solar_peak_w_m2) * sunlight
            neighbor_flux = arrays.neighbor_exchange_w_m2k * _laplacian_no_wrap(temperature)
            air_flux = -arrays.air_exchange_w_m2k * (temperature - ambient[index])
            evap_flux = np.minimum(
                np.float32(config.max_evap_cooling_w_m2),
                solar[index]
                * (
                    arrays.surface_evap_factor * np.float32(config.vegetation_cooling_peak_w_m2)
                    + arrays.tree_evap_factor * np.float32(config.tree_cooling_peak_w_m2)
                ),
            )
            temperature = (
                temperature
                + dt_seconds
                / arrays.heat_capacity_j_m2k
                * (solar_flux + neighbor_flux + air_flux - evap_flux)
            ).astype(np.float32)
            outputs.append(temperature.copy())
        execution_ms = (time.perf_counter() - execution_started) * 1000
        return BackendResult(
            temperatures_c=np.stack(outputs).astype(np.float32),
            device="numpy-cpu",
            compile_duration_ms=setup_ms,
            execution_duration_ms=execution_ms,
        )
