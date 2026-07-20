"""Backend-selecting deterministic simulation service without silent fallbacks."""

from __future__ import annotations

import numpy as np

from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import SimulationInput, SimulationResult
from urban_green_digital_twin.simulation.arrays import prepare_arrays
from urban_green_digital_twin.simulation.backends.base import TemperatureBackend
from urban_green_digital_twin.simulation.backends.jax_backend import JaxBackend
from urban_green_digital_twin.simulation.backends.numpy_backend import NumpyBackend
from urban_green_digital_twin.simulation.metrics import calculate_metrics
from urban_green_digital_twin.simulation.shadows import calculate_shadow_fields


class SimulationUnstableError(ValueError):
    """Raised before execution when the explicit scheme exceeds its safety bound."""


def validate_stability(request: SimulationInput) -> None:
    """Reject unstable explicit timesteps without silently changing configuration."""
    dt_seconds = request.config.timestep_minutes * 60
    worst = 0.0
    for material in request.scenario.material_properties:
        factor = (
            dt_seconds
            / material.heat_capacity_j_m2k
            * (material.air_exchange_w_m2k + 4.0 * material.neighbor_exchange_w_m2k)
        )
        worst = max(worst, factor)
    if worst > request.config.stability_limit:
        scale = request.config.stability_limit / worst
        recommended = max(1, int(request.config.timestep_minutes * scale))
        raise SimulationUnstableError(
            f"SIMULATION_UNSTABLE: stability factor {worst:.4f} exceeds "
            f"{request.config.stability_limit:.4f}; use timestep_minutes <= {recommended}"
        )


def run_simulation(
    request: SimulationInput,
    comparison_temperatures_c: np.ndarray | None = None,
) -> SimulationResult:
    """Run exactly the requested backend and return validated result arrays."""
    validate_stability(request)
    arrays = prepare_arrays(request)
    combined, building, tree = calculate_shadow_fields(request)
    backend: TemperatureBackend
    if request.config.backend is SimulationBackend.JAX:
        backend = JaxBackend()
    elif request.config.backend is SimulationBackend.NUMPY:
        backend = NumpyBackend()
    else:  # Defensive because Pydantic normally prevents this state.
        raise ValueError(f"BACKEND_UNAVAILABLE: {request.config.backend}")
    raw = backend.simulate(arrays, request.weather, combined, request.config)
    influenced_cells: np.ndarray | None = None
    if request.additional_trees:
        baseline_request = request.model_copy(update={"additional_trees": (), "layout_id": None})
        baseline_arrays = prepare_arrays(baseline_request)
        _, _, baseline_tree_shadow = calculate_shadow_fields(baseline_request)
        influenced_cells = np.any(np.abs(tree - baseline_tree_shadow) > 1e-6, axis=0) | (
            np.abs(arrays.tree_evap_factor - baseline_arrays.tree_evap_factor) > 1e-6
        )
    metrics = calculate_metrics(
        request,
        raw.temperatures_c,
        combined,
        comparison_temperatures_c,
        influenced_cells,
    )
    return SimulationResult(
        scenario_id=request.scenario.scenario_id,
        backend=request.config.backend,
        seed=request.config.seed,
        dtype="float32",
        device=raw.device,
        hours=request.weather.hours,
        temperatures_c=raw.temperatures_c,
        combined_shadow_fraction=combined,
        building_shadow_fraction=building,
        tree_shadow_fraction=tree,
        metrics=metrics,
        compile_duration_ms=raw.compile_duration_ms,
        execution_duration_ms=raw.execution_duration_ms,
    )
