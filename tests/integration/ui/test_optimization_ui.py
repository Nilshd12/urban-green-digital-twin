"""Optimization UI adapter and visualization tests."""

from pathlib import Path

import pytest

from urban_green_digital_twin.domain import SimulationBackend
from urban_green_digital_twin.optimization.models import OptimizationConfig
from urban_green_digital_twin.ui.optimization_service import OptimizationUiService
from urban_green_digital_twin.visualization.candidates import candidate_traces


@pytest.mark.integration
def test_optimization_ui_service_persists_real_result_and_candidate_states(tmp_path: Path) -> None:
    """UI-P4-001: UI delegates to service and can visualize all candidate states."""
    config = OptimizationConfig(
        tree_count=1,
        budget_units=6_000,
        backend=SimulationBackend.NUMPY,
        max_candidates=6,
        max_local_rounds=0,
        greedy_candidates_per_round=4,
    )
    bundle = OptimizationUiService(tmp_path).execute(config)
    assert bundle.succeeded and bundle.run is not None
    assert bundle.artifact_directory is not None
    artifact = tmp_path / bundle.artifact_directory
    assert (artifact / "optimization_manifest.json").is_file()
    assert all(event.agent_name == "deterministic_optimizer" for event in bundle.run.events)
    traces = candidate_traces(
        bundle.run.result.candidates,
        bundle.run.result.rejected_candidates,
        bundle.run.result.optimized_layout,
        bundle.run.scenario.cell_size_m,
    )
    assert {trace.name for trace in traces} == {
        "Vorausgewählte Kandidaten",
        "Abgelehnte Kandidaten",
        "Final ausgewählte Positionen",
    }
    assert all("agent" not in (trace.name or "").casefold() for trace in traces)
