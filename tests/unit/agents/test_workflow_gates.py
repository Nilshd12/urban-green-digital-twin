"""Controlled workflow order, mandatory audit and revision-limit tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from urban_green_digital_twin.agents.models import (
    AgentProvider,
    NormalizedPlanningRequest,
    WorkflowVariant,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder
from urban_green_digital_twin.agents.workflow import (
    AgentWorkflowService,
    _candidate_ids_by_position,
    _select_best_audited_layout,
)
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse


def _response(name: str, data: dict[str, object]) -> ToolResponse:
    return ToolResponse(tool_name=name, ok=True, data=data, duration_ms=1)


def _metrics(mean: float) -> dict[str, object]:
    return {
        "modeled_quantity": "modeled_urban_surface_temperature",
        "time_series": [
            {
                "hour": 12.0,
                "mean_temperature_c": mean,
                "max_temperature_c": 56.0,
                "min_temperature_c": 25.0,
                "hot_area_fraction": 0.2,
                "hot_area_m2": 2700.0,
                "important_path_mean_temperature_c": 47.0,
                "important_path_max_temperature_c": 49.0,
                "important_path_shade_fraction": 0.03,
            }
        ],
        "peak_mean_hour": 17.5,
        "peak_mean_temperature_c": 44.0,
        "peak_local_hour": 18.0,
        "peak_local_temperature_c": 56.0,
        "daily_mean_temperature_c": mean - 3.0,
        "daily_max_temperature_c": 56.0,
        "daily_min_temperature_c": 25.0,
        "mean_surface_temperature_12_18_c": mean,
        "surface_temperature_p95_c": 52.0,
        "surface_temperature_p99_c": 54.0,
        "maximum_hot_area_m2": 2700.0,
        "maximum_hot_area_fraction": 0.35,
        "hot_area_change_vs_baseline_m2": -100.0,
        "cooling_effect_p95_c": 0.1,
        "mean_cooling_in_influenced_cells_c": 0.2,
        "important_path_mean_surface_temperature_12_18_c": 47.0,
        "important_path_shade_fraction_12_18": 0.03,
        "final_mean_temperature_c": 42.0,
        "final_max_temperature_c": 52.0,
        "final_min_temperature_c": 30.0,
        "maximum_cooling_effect_c": 2.0,
        "average_cooling_effect_c": 0.3,
        "existing_tree_count": 4,
        "added_tree_count": 6,
    }


class FakeGateway:
    def __init__(
        self,
        *,
        optimized_valid: bool = True,
        initial_valid: bool = False,
    ) -> None:
        self.records: list[SimpleNamespace] = []
        self.order: list[str] = []
        self.requests: list[tuple[str, dict[str, object]]] = []
        self.audit_count = 0
        self.optimized_valid = optimized_valid
        self.initial_valid = initial_valid

    async def call(self, role, tool_name, request, *, phase):
        del role, phase
        self.order.append(tool_name)
        self.requests.append((tool_name, request))
        self.records.append(SimpleNamespace(call_id=f"call-{len(self.records)}"))
        if tool_name == "load_scenario":
            return _response(
                tool_name,
                {"scenario_id": "demo-city-square-v1", "cell_size_m": 2.0},
            )
        if tool_name == "validate_tree_layout":
            self.audit_count += 1
            if self.audit_count == 1 and not self.initial_valid:
                return _response(
                    tool_name,
                    {
                        "valid": False,
                        "violations": [
                            {
                                "code": "UTILITY_PROTECTION_OCCUPIED",
                                "tree_id": "added-02",
                                "position": {"row": 14, "col": 30},
                                "description_de": "Leitungsschutzzone.",
                                "measured_value": 0,
                                "allowed_limit": 2,
                                "unit": "m",
                                "correction_de": "Verschieben.",
                            },
                            {
                                "code": "IMPORTANT_PATH_OCCUPIED",
                                "tree_id": "added-03",
                                "position": {"row": 23, "col": 10},
                                "description_de": "Wichtiger Weg.",
                                "measured_value": 0,
                                "allowed_limit": 2,
                                "unit": "m",
                                "correction_de": "Verschieben.",
                            },
                        ],
                    },
                )
            optimizer_audit = 2 if self.initial_valid else 3
            if self.audit_count == optimizer_audit and not self.optimized_valid:
                return _response(
                    tool_name,
                    {
                        "valid": False,
                        "violations": [
                            {
                                "code": "NEW_TREE_CLEARANCE",
                                "tree_id": "optimized-02",
                            }
                        ],
                    },
                )
            return _response(tool_name, {"valid": True, "violations": []})
        if tool_name == "optimize_tree_layout":
            return _response(
                tool_name,
                {
                    "run_id": "reference-run",
                    "baseline_metrics": _metrics(41.1),
                    "example_metrics": _metrics(40.8),
                    "example_score": 0.24,
                    "layout": [
                        {
                            "tree_id": f"optimized-{index:02d}",
                            "position": {"row": 8, "col": 5 + index * 4},
                            "species": "SMALL",
                        }
                        for index in range(1, 7)
                    ],
                    "cost_units": 15_000.0,
                    "optimized_metrics": _metrics(40.6),
                    "score": 0.28,
                },
            )
        if tool_name == "compare_scenarios":
            return _response(
                tool_name,
                {
                    "definition": "layout_minus_baseline",
                    "mean_temperature_k": -0.5,
                    "p95_temperature_k": -0.2,
                    "hot_area_m2": -200.0,
                    "path_temperature_k": -0.3,
                },
            )
        raise AssertionError(tool_name)

    async def call_many(self, role, requests, *, phase):
        del role, phase
        names = [name for name, _ in requests]
        self.order.extend(names)
        self.requests.extend(requests)
        self.records.extend(
            SimpleNamespace(call_id=f"call-{len(self.records) + index}")
            for index in range(len(names))
        )
        if names == ["get_map_state", "detect_heat_islands", "propose_candidate_cells"]:
            return tuple(_response(name, {}) for name in names)
        if names == ["simulate_temperature", "evaluate_tree_layout", "compare_scenarios"]:
            components = [
                {
                    "name": "mean_temperature_12_18",
                    "baseline_value": 41.1,
                    "layout_value": 40.8,
                    "unit": "°C",
                }
            ]
            return (
                _response(names[0], {"metrics": _metrics(40.8)}),
                _response(
                    names[1],
                    {
                        "valid": True,
                        "metrics": _metrics(40.8),
                        "objective": {"total_score": 0.24, "components": components},
                    },
                ),
                _response(
                    names[2],
                    {
                        "definition": "layout_minus_baseline",
                        "mean_temperature_k": -0.3,
                        "p95_temperature_k": -0.1,
                        "hot_area_m2": -100.0,
                        "path_temperature_k": -0.2,
                    },
                ),
            )
        raise AssertionError(names)


def _service(
    tmp_path: Path,
    max_revisions: int,
    *,
    optimized_valid: bool = True,
    initial_valid: bool = False,
) -> tuple[AgentWorkflowService, FakeGateway]:
    recorder = WorkflowEventRecorder(
        "run",
        tmp_path,
        AgentProvider.SCRIPTED_DEMO,
        "session",
        "invocation",
        terminal=False,
    )
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Test",
        tree_count=6,
        budget_units=30000,
        workflow=WorkflowVariant.GUIDED,
        max_revisions=max_revisions,
    )
    service = AgentWorkflowService(
        request=request,
        provider=ScriptedDecisionProvider(),
        settings=Settings(_env_file=None),
        recorder=recorder,
        output=tmp_path,
    )
    gateway = FakeGateway(
        optimized_valid=optimized_valid,
        initial_valid=initial_valid,
    )
    service.gateway = gateway
    return service, gateway


@pytest.mark.unit
def test_agt_020_candidate_ids_are_indexed_only_from_actual_tool_evidence() -> None:
    candidate = {
        "candidate_id": "actual-tool-cell-08-18",
        "position": {"row": 8, "col": 18},
        "allowed_species": ["SMALL", "MEDIUM"],
        "score": {
            "local_temperature": 0.8,
            "heat_island_proximity": 0.7,
            "important_path_proximity": 0.6,
            "unshaded_potential": 0.9,
            "spatial_distribution": 0.5,
            "canopy_influence": 0.4,
            "total": 0.7,
        },
        "local_temperature_c": 51.2,
        "distance_to_important_path_m": 4.0,
        "existing_shadow_fraction": 0.1,
    }

    indexed = _candidate_ids_by_position([{"candidates": [candidate]}])

    assert indexed == {(8, 18): "actual-tool-cell-08-18"}
    assert (14, 30) not in indexed


@pytest.mark.unit
@pytest.mark.asyncio
async def test_workflow_cannot_skip_auditor_and_analyst_runs_only_after_approval(
    tmp_path: Path,
) -> None:
    service, gateway = _service(tmp_path, 2)
    result = await service.execute()
    assert result.final_decision.approved
    assert result.final_decision.selected_layout_id == "reference-run"
    assert result.final_decision.final_next_action == "completed"
    assert result.final_layout[0]["tree_id"] == "optimized-01"
    assert len(result.layout_evaluations) == 2
    assert result.layout_evaluations[0].metric_metadata is not None
    assert (
        result.layout_evaluations[0].metric_metadata.modeled_quantity
        == "modeled_urban_surface_temperature"
    )
    assert "modeled_quantity" not in result.final_metrics
    assert result.climate_analysis.metrics[0].layout_value == 40.8
    assert result.llm_call_count == 0
    assert Settings(_env_file=None).agent_max_llm_calls == 8
    assert len(result.audit_reports) == 2
    assert service.loaded_scenario_id == "demo-city-square-v1"
    scenario_requests = [request for _, request in gateway.requests if "scenario_id" in request]
    assert scenario_requests
    assert all(request["scenario_id"] == "demo-city-square" for request in scenario_requests)
    comparison_request = next(
        request for name, request in gateway.requests if name == "compare_scenarios"
    )
    assert comparison_request["scenario_id"] == "demo-city-square"
    assert "trees" in comparison_request
    first_audit = gateway.order.index("validate_tree_layout")
    second_audit = gateway.order.index("validate_tree_layout", first_audit + 1)
    analyst = gateway.order.index("simulate_temperature")
    assert first_audit < second_audit < analyst


@pytest.mark.unit
@pytest.mark.asyncio
async def test_branch_initial_layout_can_be_accepted_without_revision(
    tmp_path: Path,
) -> None:
    service, gateway = _service(tmp_path, 2, initial_valid=True)

    result = await service.execute()

    assert result.revision_count == 0
    assert len(result.proposals) == 1
    assert len(result.audit_reports) == 1
    assert result.audit_reports[0].approved
    assert gateway.audit_count == 2
    assert result.final_decision.final_next_action == "completed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_workflow_stops_at_revision_limit_before_analysis(tmp_path: Path) -> None:
    service, gateway = _service(tmp_path, 0)
    with pytest.raises(RuntimeError, match="AUDIT_REJECTED"):
        await service.execute()
    assert "simulate_temperature" not in gateway.order


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rejected_optimized_layout_falls_back_to_last_approved_planner(
    tmp_path: Path,
) -> None:
    service, gateway = _service(tmp_path, 2, optimized_valid=False)

    result = await service.execute()

    approved_planner = result.proposals[-1]
    assert result.final_decision.selected_layout_id == approved_planner.proposal_id
    assert result.final_layout[0]["tree_id"] == approved_planner.trees[0].tree_id
    assert result.layout_evaluations[0].audit_approved
    assert not result.layout_evaluations[1].audit_approved
    assert gateway.order.count("compare_scenarios") == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_successful_final_coordinator_is_deterministic_and_uses_no_tools(
    tmp_path: Path,
) -> None:
    service, gateway = _service(tmp_path, 2)
    result = await service.execute()
    selected = _select_best_audited_layout(result.layout_evaluations)
    proposal = result.proposals[-1]
    tool_calls_before = len(gateway.records)

    class FinalOnlyProvider(LiveDecisionProvider):
        decide_calls = 0
        trace_calls = 0

        async def decide(self, role, schema, prompt, **kwargs):
            del role, schema, prompt, kwargs
            self.decide_calls += 1
            raise AssertionError("coordinator_final must not invoke decide")

        async def trace_deterministic_final(self, decision, **kwargs):
            self.trace_calls += 1
            assert decision.selected_layout_id == selected.layout_id
            assert kwargs == {
                "session_id": service.recorder.session_id,
                "invocation_id": service.recorder.invocation_id,
            }

    provider = FinalOnlyProvider.__new__(FinalOnlyProvider)
    service.provider = provider

    decision = await service._final_decision(
        proposal,
        result.climate_analysis,
        selected,
    )

    assert provider.decide_calls == 0
    assert provider.trace_calls == 1
    assert len(gateway.records) == tool_calls_before
    assert decision.selected_layout_id == selected.layout_id
    assert decision.final_next_action == "completed"
