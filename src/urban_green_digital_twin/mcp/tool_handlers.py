"""Thin domain MCP handlers delegating to simulation and optimization services."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from urban_green_digital_twin.domain.models import DISCLAIMER, SimulationConfig, SimulationInput
from urban_green_digital_twin.events import JsonlEventSink
from urban_green_digital_twin.mcp.registry import (
    export_path,
    layout_by_id,
    mcp_run_directory,
    scenario_by_id,
)
from urban_green_digital_twin.mcp.tool_schemas import (
    CandidateInput,
    EvaluationInput,
    ExportInput,
    HeatIslandInput,
    LayoutInput,
    OptimizeToolInput,
    ScenarioInput,
    SimulationToolInput,
    ToolError,
    ToolResponse,
)
from urban_green_digital_twin.optimization.candidates import propose_candidate_cells
from urban_green_digital_twin.optimization.constraints import validate_tree_layout
from urban_green_digital_twin.optimization.heat_islands import detect_heat_islands
from urban_green_digital_twin.optimization.models import OptimizationConfig
from urban_green_digital_twin.optimization.objective import calculate_objective
from urban_green_digital_twin.optimization.result_store import save_optimization_result
from urban_green_digital_twin.optimization.service import OptimizationService
from urban_green_digital_twin.scenarios import load_tree_layout, scenario_fingerprint
from urban_green_digital_twin.simulation import generate_weather, run_simulation


def _run(tool_name: str, operation: Callable[[], dict[str, JsonValue]]) -> ToolResponse:
    started = time.perf_counter()
    try:
        data = operation()
    except (OSError, ValueError, RuntimeError) as error:
        message = str(error)
        code = message.split(":", 1)[0] if ":" in message else "TOOL_FAILED"
        return ToolResponse(
            tool_name=tool_name,
            ok=False,
            error=ToolError(
                code=code,
                message=message,
                retryable=code in {"TIMEOUT", "IO_ERROR"},
                remediation="Eingabe-IDs und lokale Artefakte prüfen.",
            ),
            duration_ms=(time.perf_counter() - started) * 1000,
        )
    return ToolResponse(
        tool_name=tool_name,
        ok=True,
        data=data,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


def _simulation(request: SimulationToolInput):
    scenario = scenario_by_id(request.scenario_id)
    trees = layout_by_id(request.layout_id, request.trees)
    config = SimulationConfig.model_validate(
        {
            **scenario.default_config.model_dump(),
            "backend": request.backend,
            "seed": request.seed,
            "hot_threshold_c": request.hot_threshold_c,
        }
    )
    simulation_input = SimulationInput(
        scenario=scenario,
        layout_id=request.layout_id,
        additional_trees=trees,
        config=config,
        weather=generate_weather(config),
    )
    return scenario, trees, run_simulation(simulation_input)


def load_scenario_handler(request: ScenarioInput) -> ToolResponse:
    return _run(
        "load_scenario",
        lambda: _scenario_summary(request.scenario_id),
    )


def _scenario_summary(scenario_id: str) -> dict[str, JsonValue]:
    scenario = scenario_by_id(scenario_id)
    return {
        "scenario_id": scenario.scenario_id,
        "name": scenario.name,
        "synthetic": scenario.synthetic,
        "shape": [scenario.height, scenario.width],
        "cell_size_m": scenario.cell_size_m,
        "fingerprint": scenario_fingerprint(scenario),
        "disclaimer": DISCLAIMER,
    }


def get_map_state_handler(request: ScenarioInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario = scenario_by_id(request.scenario_id)
        return {
            "scenario_id": scenario.scenario_id,
            "shape": [scenario.height, scenario.width],
            "cell_size_m": scenario.cell_size_m,
            "layer_counts": {
                "plantable": int(np.count_nonzero(scenario.plantable_mask)),
                "important_paths": int(np.count_nonzero(scenario.important_path_mask)),
                "normal_paths": int(np.count_nonzero(scenario.normal_path_mask)),
                "utilities": int(np.count_nonzero(scenario.utility_protection_mask)),
                "restricted": int(np.count_nonzero(scenario.restricted_mask)),
                "buildings": int(np.count_nonzero(np.asarray(scenario.building_height_m) > 0)),
            },
            "existing_trees": [tree.model_dump(mode="json") for tree in scenario.existing_trees],
        }

    return _run("get_map_state", operation)


def detect_heat_islands_handler(request: HeatIslandInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        simulation_request = SimulationToolInput(
            scenario_id=request.scenario_id,
            backend=request.backend,
            seed=request.seed,
            hot_threshold_c=request.threshold_c,
        )
        scenario, _, result = _simulation(simulation_request)
        islands = detect_heat_islands(
            scenario,
            result,
            threshold_c=request.threshold_c,
            connectivity=request.connectivity,
            max_results=request.max_results,
        )
        return {"heat_islands": [item.model_dump(mode="json") for item in islands]}

    return _run("detect_heat_islands", operation)


def propose_candidate_cells_handler(request: CandidateInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario, _, baseline = _simulation(
            SimulationToolInput(
                scenario_id=request.scenario_id,
                backend=request.backend,
                seed=request.seed,
                hot_threshold_c=request.threshold_c,
            )
        )
        config = OptimizationConfig(
            max_candidates=request.candidate_limit,
            allowed_species=request.allowed_species,
            backend=request.backend,
            seed=request.seed,
        )
        candidates, rejected = propose_candidate_cells(scenario, baseline, config)
        return {
            "candidates": [item.model_dump(mode="json") for item in candidates],
            "precheck_rejected_count": len(rejected),
        }

    return _run("propose_candidate_cells", operation)


def validate_tree_layout_handler(request: LayoutInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario = scenario_by_id(request.scenario_id)
        config = OptimizationConfig(
            tree_count=request.tree_count,
            budget_units=request.budget_units,
        )
        report = validate_tree_layout(scenario, request.trees, config)
        return report.model_dump(mode="json")

    return _run("validate_tree_layout", operation)


def simulate_temperature_handler(request: SimulationToolInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        _, trees, result = _simulation(request)
        return {
            "layout_tree_count": len(trees),
            "backend": result.backend.value,
            "seed": result.seed,
            "shape": list(result.temperatures_c.shape),
            "metrics": result.metrics.model_dump(mode="json"),
        }

    return _run("simulate_temperature", operation)


def evaluate_tree_layout_handler(request: EvaluationInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario = scenario_by_id(request.scenario_id)
        trees = layout_by_id(request.layout_id, request.trees)
        config = OptimizationConfig(
            tree_count=max(1, len(trees)),
            budget_units=request.budget_units,
            backend=request.backend,
            seed=request.seed,
            weights=request.weights,
        )
        validation = validate_tree_layout(scenario, trees, config)
        if not validation.valid:
            return {"valid": False, "constraint_result": validation.model_dump(mode="json")}
        baseline_request = SimulationToolInput(
            scenario_id=request.scenario_id,
            backend=request.backend,
            seed=request.seed,
            hot_threshold_c=request.hot_threshold_c,
        )
        _, _, baseline = _simulation(baseline_request)
        sim_config = SimulationConfig.model_validate(
            {
                **scenario.default_config.model_dump(),
                "backend": request.backend,
                "seed": request.seed,
                "hot_threshold_c": request.hot_threshold_c,
            }
        )
        layout_result = run_simulation(
            SimulationInput(
                scenario=scenario,
                layout_id=request.layout_id or "inline-layout",
                additional_trees=trees,
                config=sim_config,
                weather=generate_weather(sim_config),
            ),
            baseline.temperatures_c,
        )
        objective = calculate_objective(
            baseline.metrics, layout_result.metrics, scenario, trees, config
        )
        return {
            "valid": True,
            "constraint_result": validation.model_dump(mode="json"),
            "metrics": layout_result.metrics.model_dump(mode="json"),
            "objective": objective.model_dump(mode="json"),
        }

    return _run("evaluate_tree_layout", operation)


def compare_scenarios_handler(request: SimulationToolInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario = scenario_by_id(request.scenario_id)
        trees = layout_by_id(request.layout_id, request.trees)
        baseline_request = request.model_copy(update={"layout_id": None, "trees": ()})
        _, _, baseline = _simulation(baseline_request)
        config = SimulationConfig.model_validate(
            {
                **scenario.default_config.model_dump(),
                "backend": request.backend,
                "seed": request.seed,
                "hot_threshold_c": request.hot_threshold_c,
            }
        )
        layout = run_simulation(
            SimulationInput(
                scenario=scenario,
                layout_id=request.layout_id or "inline-layout",
                additional_trees=trees,
                config=config,
                weather=generate_weather(config),
            ),
            baseline.temperatures_c,
        )
        return {
            "definition": "layout_minus_baseline",
            "mean_temperature_k": (
                layout.metrics.daily_mean_temperature_c - baseline.metrics.daily_mean_temperature_c
            ),
            "p95_temperature_k": (
                layout.metrics.surface_temperature_p95_c
                - baseline.metrics.surface_temperature_p95_c
            ),
            "hot_area_m2": layout.metrics.maximum_hot_area_m2
            - baseline.metrics.maximum_hot_area_m2,
            "path_temperature_k": (
                layout.metrics.important_path_mean_surface_temperature_12_18_c
                - baseline.metrics.important_path_mean_surface_temperature_12_18_c
            ),
        }

    return _run("compare_scenarios", operation)


def optimize_tree_layout_handler(request: OptimizeToolInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        scenario = scenario_by_id(request.scenario_id)
        example = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
        config = OptimizationConfig(
            tree_count=request.tree_count,
            budget_units=request.budget_units,
            backend=request.backend,
            seed=request.seed,
            max_candidates=request.max_candidates,
            max_local_rounds=request.max_local_rounds,
            greedy_candidates_per_round=min(8, request.max_candidates),
            local_candidates_per_round=min(5, request.max_candidates),
            allowed_species=request.allowed_species,
            weights=request.weights,
        )
        output = mcp_run_directory(request.run_id)
        if output.exists():
            raise ValueError("STATE_CONFLICT: MCP run_id already exists")
        output.mkdir(parents=True)
        run = OptimizationService().optimize(
            scenario,
            example,
            config,
            run_id=request.run_id,
            event_sink=JsonlEventSink(output / "event_log.jsonl"),
        )
        save_optimization_result(output, run.result)
        return {
            "run_id": request.run_id,
            "status": run.result.status.value,
            "layout": [tree.model_dump(mode="json") for tree in run.result.optimized_layout],
            "score": run.result.objective.total_score,
            "cost_units": run.result.total_cost_units,
            "baseline_metrics": run.result.baseline_metrics.model_dump(mode="json"),
            "example_metrics": run.result.example_layout_metrics.model_dump(mode="json"),
            "example_score": run.result.example_objective.total_score,
            "optimized_metrics": run.result.optimized_metrics.model_dump(mode="json"),
            "optimized_objective": run.result.objective.model_dump(mode="json"),
            "artifact_directory": f"runs/mcp/{request.run_id}",
        }

    return _run("optimize_tree_layout", operation)


def export_results_handler(request: ExportInput) -> ToolResponse:
    def operation() -> dict[str, JsonValue]:
        source = mcp_run_directory(request.run_id) / "optimization_manifest.json"
        if not source.is_file():
            raise ValueError("RUN_NOT_FOUND: optimization run does not exist")
        target = export_path(request.filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": request.run_id,
            "disclaimer": DISCLAIMER,
            "manifest": json.loads(source.read_text(encoding="utf-8")),
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "run_id": request.run_id,
            "relative_path": f"exports/{target.name}",
            "size_bytes": target.stat().st_size,
        }

    return _run("export_results", operation)
