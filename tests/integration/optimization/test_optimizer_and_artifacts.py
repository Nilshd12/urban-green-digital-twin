"""Integration acceptance for deterministic service, CLI and artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from urban_green_digital_twin.domain import SimulationBackend
from urban_green_digital_twin.events import JsonlEventSink
from urban_green_digital_twin.optimization.constraints import validate_tree_layout
from urban_green_digital_twin.optimization.models import OptimizationConfig
from urban_green_digital_twin.optimization.result_store import (
    save_optimization_result,
    verify_optimization_manifest,
)
from urban_green_digital_twin.optimization.service import OptimizationService
from urban_green_digital_twin.optimize_cli import main as optimize_main
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout


@pytest.fixture(scope="module")
def source_data():
    return (
        load_scenario(Path("data/scenarios/demo_city_square.json")),
        load_tree_layout(Path("data/layouts/example_tree_layout.json")),
    )


@pytest.mark.integration
def test_standard_jax_optimizer_meets_phase_4_success_criteria(source_data) -> None:
    """OPT-STD-001/AGT-025: the exact presentation optimizer finishes offline."""
    scenario, example = source_data
    config = OptimizationConfig(
        tree_count=6,
        budget_units=30_000,
        backend=SimulationBackend.JAX,
        seed=42,
        max_candidates=60,
        max_local_rounds=12,
        greedy_candidates_per_round=8,
        local_candidates_per_round=5,
    )
    run = OptimizationService().optimize(scenario, example, config)
    result = run.result
    assert len(result.optimized_layout) == 6
    assert result.total_cost_units <= 30_000
    assert validate_tree_layout(scenario, result.optimized_layout, result.config).valid
    assert result.objective.total_score >= result.example_objective.total_score
    assert result.objective.total_score > 0
    assert (
        result.optimized_metrics.surface_temperature_p95_c
        < result.baseline_metrics.surface_temperature_p95_c
        or result.optimized_metrics.maximum_hot_area_m2
        < result.baseline_metrics.maximum_hot_area_m2
    )
    assert (
        result.optimized_metrics.important_path_mean_surface_temperature_12_18_c
        < result.baseline_metrics.important_path_mean_surface_temperature_12_18_c
        or result.optimized_metrics.important_path_shade_fraction_12_18
        > result.baseline_metrics.important_path_shade_fraction_12_18
    )


@pytest.mark.integration
def test_small_numpy_run_is_reproducible_and_artifacts_are_portable(
    source_data, tmp_path: Path
) -> None:
    """OPT-REP-001/ART-001: equal seed yields equal layout and checksummed files."""
    scenario, example = source_data
    config = OptimizationConfig(
        tree_count=1,
        budget_units=6_000,
        backend=SimulationBackend.NUMPY,
        max_candidates=6,
        max_local_rounds=0,
        greedy_candidates_per_round=4,
    )
    first_output = tmp_path / "first"
    first_output.mkdir()
    first = OptimizationService().optimize(
        scenario,
        example,
        config,
        run_id="repeatable",
        event_sink=JsonlEventSink(first_output / "event_log.jsonl"),
    )
    second = OptimizationService().optimize(scenario, example, config, run_id="repeatable")
    assert first.result.optimized_layout == second.result.optimized_layout
    assert first.result.objective == second.result.objective
    save_optimization_result(first_output, first.result)
    assert verify_optimization_manifest(first_output)
    expected = {
        "optimization_manifest.json",
        "optimization_config.json",
        "baseline_metrics.json",
        "example_layout_metrics.json",
        "optimized_layout.json",
        "optimized_metrics.json",
        "objective_breakdown.json",
        "optimization_trace.json",
        "rejected_candidates.json",
        "event_log.jsonl",
    }
    assert expected == {item.name for item in first_output.iterdir()}
    assert "C:\\Users" not in "".join(
        item.read_text(encoding="utf-8")
        for item in first_output.iterdir()
        if item.suffix in {".json", ".jsonl"}
    )


@pytest.mark.integration
def test_cli_validation_and_overwrite_protection(tmp_path: Path, capsys) -> None:
    """CLI-001: invalid weights/budget and an existing output return non-zero."""
    common = [
        "--scenario",
        "data/scenarios/demo_city_square.json",
        "--backend",
        "numpy",
        "--tree-count",
        "1",
        "--max-candidates",
        "6",
        "--max-local-rounds",
        "0",
    ]
    invalid_weights = tmp_path / "bad-weights"
    assert optimize_main([*common, "--weight-mean", "0.9", "--output", str(invalid_weights)]) == 1
    invalid_budget = tmp_path / "bad-budget"
    assert optimize_main([*common, "--budget", "1", "--output", str(invalid_budget)]) == 1
    existing = tmp_path / "existing"
    existing.mkdir()
    assert optimize_main([*common, "--output", str(existing)]) == 2
    assert "--overwrite" in capsys.readouterr().err
