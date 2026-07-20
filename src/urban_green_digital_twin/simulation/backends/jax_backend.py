"""Primary pure-JAX CPU backend using one JIT-compiled ``lax.scan`` core."""

from __future__ import annotations

import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from urban_green_digital_twin.domain.models import SimulationConfig, WeatherProfile
from urban_green_digital_twin.simulation.arrays import PreparedArrays
from urban_green_digital_twin.simulation.backends.base import BackendResult


def _laplacian_no_wrap(temperature: jax.Array) -> jax.Array:
    padded = jnp.pad(temperature, ((1, 1), (1, 1)), mode="edge")
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - jnp.float32(4.0) * temperature
    )


@jax.jit
def _simulate_core(
    initial_temperature: jax.Array,
    ambient: jax.Array,
    solar: jax.Array,
    shadows: jax.Array,
    absorptivity: jax.Array,
    heat_capacity: jax.Array,
    neighbor_exchange: jax.Array,
    air_exchange: jax.Array,
    surface_evap: jax.Array,
    tree_evap: jax.Array,
    scalars: jax.Array,
) -> jax.Array:
    dt_seconds, solar_peak, vegetation_peak, tree_peak, maximum_evap = scalars

    def step(temperature: jax.Array, forcing: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        ambient_value, solar_value, shadow = forcing
        sunlight = solar_value * (jnp.float32(1.0) - shadow)
        solar_flux = absorptivity * solar_peak * sunlight
        neighbor_flux = neighbor_exchange * _laplacian_no_wrap(temperature)
        air_flux = -air_exchange * (temperature - ambient_value)
        evap_flux = jnp.minimum(
            maximum_evap,
            solar_value * (surface_evap * vegetation_peak + tree_evap * tree_peak),
        )
        updated = temperature + dt_seconds / heat_capacity * (
            solar_flux + neighbor_flux + air_flux - evap_flux
        )
        return updated, updated

    _, states = jax.lax.scan(
        step,
        initial_temperature,
        (ambient[1:], solar[1:], shadows[1:]),
    )
    return jnp.concatenate((initial_temperature[jnp.newaxis, ...], states), axis=0)


class JaxBackend:
    """JAX CPU float32 backend with explicit compile and warm execution timings."""

    def simulate(
        self,
        arrays: PreparedArrays,
        weather: WeatherProfile,
        shadows: np.ndarray,
        config: SimulationConfig,
    ) -> BackendResult:
        jax.config.update("jax_enable_x64", False)
        arguments = (
            jnp.asarray(arrays.initial_temperature_c, dtype=jnp.float32),
            jnp.asarray(weather.ambient_temperature_c, dtype=jnp.float32),
            jnp.asarray(weather.solar_intensity, dtype=jnp.float32),
            jnp.asarray(shadows, dtype=jnp.float32),
            jnp.asarray(arrays.absorptivity, dtype=jnp.float32),
            jnp.asarray(arrays.heat_capacity_j_m2k, dtype=jnp.float32),
            jnp.asarray(arrays.neighbor_exchange_w_m2k, dtype=jnp.float32),
            jnp.asarray(arrays.air_exchange_w_m2k, dtype=jnp.float32),
            jnp.asarray(arrays.surface_evap_factor, dtype=jnp.float32),
            jnp.asarray(arrays.tree_evap_factor, dtype=jnp.float32),
            jnp.asarray(
                [
                    config.timestep_minutes * 60,
                    config.solar_peak_w_m2,
                    config.vegetation_cooling_peak_w_m2,
                    config.tree_cooling_peak_w_m2,
                    config.max_evap_cooling_w_m2,
                ],
                dtype=jnp.float32,
            ),
        )
        compile_started = time.perf_counter()
        compiled_result = _simulate_core(*arguments)
        compiled_result.block_until_ready()
        compile_ms = (time.perf_counter() - compile_started) * 1000
        execution_started = time.perf_counter()
        result = _simulate_core(*arguments)
        result.block_until_ready()
        execution_ms = (time.perf_counter() - execution_started) * 1000
        return BackendResult(
            temperatures_c=np.asarray(result, dtype=np.float32),
            device=str(jax.devices()[0]),
            compile_duration_ms=compile_ms,
            execution_duration_ms=execution_ms,
        )
