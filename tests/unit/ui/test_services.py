"""UI-service delegation, cache and error-contract tests."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import pytest

from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import DISCLAIMER
from urban_green_digital_twin.scenarios import load_scenario
from urban_green_digital_twin.ui import services
from urban_green_digital_twin.ui.components.export_view import (
    _comparison_csv,
    _export_payload,
    figure_html,
)
from urban_green_digital_twin.ui.services import SimulationUiService, build_cache_key
from urban_green_digital_twin.ui.view_models import RunSelection


@pytest.mark.unit
def test_ui_service_cache_key_distinguishes_backend_layout_config_and_threshold() -> None:
    """UI-006: cache identity includes every requested influencing input."""
    scenario = load_scenario(Path("data/scenarios/demo_city_square.json"))
    layout = Path("data/layouts/example_tree_layout.json")
    base = build_cache_key(scenario, None, RunSelection.BASELINE, SimulationBackend.JAX, 42, 50.0)
    variants = {
        build_cache_key(scenario, layout, RunSelection.COMPARISON, SimulationBackend.JAX, 42, 50.0),
        build_cache_key(scenario, None, RunSelection.BASELINE, SimulationBackend.NUMPY, 42, 50.0),
        build_cache_key(scenario, None, RunSelection.BASELINE, SimulationBackend.JAX, 99, 50.0),
        build_cache_key(scenario, None, RunSelection.BASELINE, SimulationBackend.JAX, 42, 48.0),
    }
    assert base not in variants
    assert len(variants) == 4


@pytest.mark.unit
def test_ui_service_calls_only_existing_simulation_service_and_writes_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UI-010: the UI service delegates exactly once for a baseline."""
    actual = services.run_simulation
    calls: list[SimulationBackend] = []

    def recording_run(request, comparison_temperatures_c=None):
        calls.append(request.config.backend)
        return actual(request, comparison_temperatures_c)

    monkeypatch.setattr(services, "run_simulation", recording_run)
    service = SimulationUiService(tmp_path)
    bundle = service.execute(
        selection=RunSelection.BASELINE,
        backend=SimulationBackend.NUMPY,
        seed=42,
        hot_threshold_c=50.0,
    )
    assert bundle.succeeded
    assert calls == [SimulationBackend.NUMPY]
    assert bundle.baseline is not None
    artifact = tmp_path / str(bundle.baseline.artifact_directory)
    assert (artifact / "manifest.json").is_file()
    assert all(event.agent_name == "simulation_engine" for event in bundle.events)
    assert _export_payload(bundle)["disclaimer"] == DISCLAIMER
    assert DISCLAIMER in _comparison_csv(bundle)
    assert DISCLAIMER in figure_html(go.Figure())


@pytest.mark.unit
def test_ui_service_never_falls_back_after_requested_backend_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIM-011/UI-009: a JAX failure is visible and never invokes NumPy."""
    calls = 0

    def failing_run(request, comparison_temperatures_c=None):
        nonlocal calls
        calls += 1
        raise RuntimeError("BACKEND_UNAVAILABLE: requested JAX backend failed")

    monkeypatch.setattr(services, "run_simulation", failing_run)
    bundle = SimulationUiService(tmp_path).execute(
        selection=RunSelection.COMPARISON,
        backend=SimulationBackend.JAX,
        seed=42,
        hot_threshold_c=50.0,
    )
    assert not bundle.succeeded
    assert calls == 1
    assert bundle.error is not None
    assert bundle.error.code == "BACKEND_UNAVAILABLE"
    assert "NumPy" not in bundle.error.message
    assert bundle.events[-1].status.value == "failed"


@pytest.mark.unit
def test_ui_service_loads_only_verified_artifacts_below_run_root(tmp_path: Path) -> None:
    """UI-009: stored runs are verified and arbitrary external paths are rejected."""
    service = SimulationUiService(tmp_path)
    bundle = service.execute(
        selection=RunSelection.BASELINE,
        backend=SimulationBackend.NUMPY,
        seed=42,
        hot_threshold_c=50.0,
    )
    assert bundle.baseline is not None
    stored = service.load_stored_run(tmp_path / str(bundle.baseline.artifact_directory))
    assert stored.result.temperatures_c.shape == (25, 48, 48)
    with pytest.raises(ValueError, match="PATH_NOT_ALLOWED"):
        service.load_stored_run(tmp_path.parent)
