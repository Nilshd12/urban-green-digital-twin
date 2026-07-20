"""Offline regressions for Coordinator output enrichment and workflow control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from urban_green_digital_twin.agents.factory import load_role_prompt
from urban_green_digital_twin.agents.models import (
    AgentProvider,
    CoordinatorPlan,
    CoordinatorPlanOutput,
    InvalidAgentOutputDiagnostic,
    NormalizedPlanningRequest,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder
from urban_green_digital_twin.agents.structured_output import validate_structured_output
from urban_green_digital_twin.agents.workflow import AgentWorkflowService
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.enums import TreeSpecies


def _request(
    *, user_request: str = "Synthetic offline Coordinator regression."
) -> NormalizedPlanningRequest:
    return NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request=user_request,
        tree_count=6,
        budget_units=30_000,
        objective_weights={
            "mean_temperature": 0.4,
            "p95_temperature": 0.2,
            "hot_area": 0.2,
            "important_paths": 0.2,
        },
        allowed_species=(TreeSpecies.SMALL, TreeSpecies.MEDIUM),
        max_revisions=2,
        seed=87,
        assumptions=("Synthetic data only.",),
    )


def _coordinator_payload(next_requested_action: str) -> dict[str, object]:
    return {
        "request_id": "request-offline-regression",
        "workflow_steps": [
            "scenario_and_baseline",
            "planner",
            "auditor",
            "climate_analysis",
            "final_decision",
        ],
        "decision_summary": "Feste Workflow-Schritte und Pflichtgates bestätigt.",
        "next_requested_action": next_requested_action,
    }


class _OfflineLiveCoordinatorProvider(LiveDecisionProvider):
    """Exercise the shared live workflow boundary without creating an ADK runner."""

    def __init__(self, output: CoordinatorPlanOutput) -> None:
        self.output = output
        self.event_callback = None
        self.llm_call_count = 0
        self.seen_schema: type[BaseModel] | None = None
        self.seen_prompt = ""

    async def decide(
        self,
        role: AgentRole,
        schema: type[BaseModel],
        prompt: str,
        *,
        session_id: str,
        invocation_id: str,
    ) -> Any:
        del role, session_id, invocation_id
        self.seen_schema = schema
        self.seen_prompt = prompt
        return self.output


@pytest.mark.unit
def test_coordinator_llm_output_schema_omits_all_authoritative_request_fields() -> None:
    properties = CoordinatorPlanOutput.model_json_schema()["properties"]
    assert {
        "normalized_request",
        "scenario_id",
        "user_request",
        "tree_count",
        "budget_units",
        "objective_weights",
        "allowed_species",
        "workflow",
        "max_revisions",
        "seed",
        "assumptions",
    }.isdisjoint(properties)


@pytest.mark.unit
def test_coordinator_output_payload_without_request_copy_is_valid() -> None:
    output = CoordinatorPlanOutput.model_validate(_coordinator_payload("load_baseline_and_plan"))
    assert output.request_id == "request-offline-regression"


@pytest.mark.unit
def test_application_attaches_exact_complete_original_request() -> None:
    original = _request(user_request="  Keep this exact CLI request, including spacing.  ")
    output = CoordinatorPlanOutput.model_validate(_coordinator_payload("load_baseline_and_plan"))
    plan = CoordinatorPlan.from_output(output, original_request=original)
    assert plan.normalized_request == original
    assert plan.normalized_request.user_request == original.user_request
    assert plan.normalized_request.scenario_id == "demo-city-square"
    assert plan.normalized_request.tree_count == 6
    assert plan.normalized_request.budget_units == 30_000
    assert plan.normalized_request.workflow.value == "guided"
    assert plan.normalized_request.max_revisions == 2


@pytest.mark.unit
def test_internal_coordinator_plan_still_requires_complete_normalized_request() -> None:
    with pytest.raises(ValidationError) as captured:
        CoordinatorPlan.model_validate(_coordinator_payload("load_baseline_and_plan"))
    assert captured.value.errors(include_url=False)[0]["loc"] == ("normalized_request",)


@pytest.mark.unit
def test_model_cannot_override_scenario_or_other_authoritative_fields() -> None:
    payload = _coordinator_payload("load_baseline_and_plan")
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CoordinatorPlanOutput.model_validate(
            {
                **payload,
                "scenario_id": "demo-city-square-v1",
                "tree_count": 99,
                "budget_units": 1,
                "workflow": "free",
                "user_request": "Invented by model.",
                "max_revisions": 0,
            }
        )


@pytest.mark.unit
def test_empty_original_user_request_remains_invalid_at_domain_boundary() -> None:
    with pytest.raises(ValidationError):
        _request(user_request="")


@pytest.mark.unit
def test_conversion_preserves_plan_decisions_and_original_request() -> None:
    payload = _coordinator_payload("load_baseline_and_plan")
    output = CoordinatorPlanOutput.model_validate(payload)
    original = _request()
    plan = CoordinatorPlan.from_output(output, original_request=original)

    assert plan.request_id == output.request_id
    assert plan.normalized_request == original
    assert plan.workflow_steps == output.workflow_steps
    assert plan.decision_summary == output.decision_summary
    assert plan.next_requested_action == output.next_requested_action


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        "load_baseline_and_plan",
        "LOAD_SCENARIO",
        "load_scenario",
        "LOAD_BASELINE_AND_PLAN",
    ],
)
def test_coordinator_action_accepts_canonical_value_and_known_aliases(value: str) -> None:
    output = CoordinatorPlanOutput.model_validate(_coordinator_payload(value))
    assert output.next_requested_action == "load_baseline_and_plan"


@pytest.mark.unit
def test_coordinator_action_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError) as captured:
        CoordinatorPlanOutput.model_validate(_coordinator_payload("RUN_OPTIMIZER"))

    error = captured.value.errors(include_url=False)[0]
    assert error["loc"] == ("next_requested_action",)
    assert error["type"] == "literal_error"


@pytest.mark.unit
def test_coordinator_action_json_schema_explains_exact_workflow_value() -> None:
    field_schema = CoordinatorPlanOutput.model_json_schema()["properties"]["next_requested_action"]
    assert field_schema["const"] == "load_baseline_and_plan"
    assert "Exact workflow control value" in field_schema["description"]
    assert "'load_baseline_and_plan'" in field_schema["description"]
    assert "'LOAD_SCENARIO'" in field_schema["description"]


@pytest.mark.unit
def test_coordinator_prompt_requires_exact_workflow_literal_not_tool_name() -> None:
    prompt = load_role_prompt(AgentRole.COORDINATOR)
    assert '`next_requested_action` exakt den String `"load_baseline_and_plan"`' in prompt
    assert '"LOAD_SCENARIO"' in prompt
    assert '"load_scenario"' in prompt
    assert "nächsten Workflow-Schritt" in prompt
    assert "nicht den Namen eines MCP-Tools" in prompt
    assert "enthält absichtlich keine Requestwerte" in prompt
    assert "`scenario_id`, `tree_count`, `budget_units`, `workflow`, `user_request`" in prompt
    assert "unverändert aus dem ursprünglichen `NormalizedPlanningRequest`" in prompt
    assert "keine Versionssuffixe wie `-v1`" in prompt


@pytest.mark.unit
def test_coordinator_literal_repair_prompt_names_path_values_and_complete_object() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="coordinator",
        model_name="gemini-offline-test",
        expected_schema="CoordinatorPlanOutput",
        error_types=("literal_error",),
        field_paths=("$.next_requested_action",),
        invalid_value_summaries={"$.next_requested_action": "LOAD_SCENARIO"},
        response_preview='{"next_requested_action":"LOAD_SCENARIO"}',
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )

    prompt = LiveDecisionProvider._repair_prompt("Original coordinator task.", diagnostic)

    assert "Field:\n$.next_requested_action" in prompt
    assert 'Invalid value:\n"LOAD_SCENARIO"' in prompt
    assert 'Required exact value:\n"load_baseline_and_plan"' in prompt
    assert "complete corrected CoordinatorPlanOutput JSON object" in prompt
    assert "Do not return explanations, Markdown or tool names." in prompt


@pytest.mark.unit
def test_complete_repaired_coordinator_plan_is_returned_and_validated() -> None:
    payload = _coordinator_payload("load_baseline_and_plan")
    repaired_output = validate_structured_output(
        CoordinatorPlanOutput,
        json.dumps(payload, ensure_ascii=False),
    )
    repaired = CoordinatorPlan.from_output(
        repaired_output,
        original_request=_request(),
    )

    assert repaired.request_id == payload["request_id"]
    assert repaired.normalized_request.scenario_id == "demo-city-square"
    assert repaired.normalized_request.user_request == _request().user_request
    assert list(repaired.workflow_steps) == payload["workflow_steps"]
    assert repaired.decision_summary == payload["decision_summary"]
    assert repaired.next_requested_action == "load_baseline_and_plan"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cli_live_workflow_uses_output_schema_and_shared_conversion(
    tmp_path: Path,
) -> None:
    request = _request(user_request="Exact authoritative CLI text.")
    provider = _OfflineLiveCoordinatorProvider(
        CoordinatorPlanOutput.model_validate(_coordinator_payload("load_baseline_and_plan"))
    )
    recorder = WorkflowEventRecorder(
        "run-coordinator-output",
        tmp_path,
        AgentProvider.LIVE_GEMINI,
        "session-offline",
        "invocation-offline",
        terminal=False,
    )
    service = AgentWorkflowService(
        request=request,
        provider=provider,
        settings=Settings(_env_file=None),
        recorder=recorder,
        output=tmp_path,
    )

    plan = await service._coordinator_plan()

    assert provider.seen_schema is CoordinatorPlanOutput
    assert "keine scenario_id" in provider.seen_prompt
    assert "erfundene Suffixe wie '-v1'" in provider.seen_prompt
    assert plan.normalized_request == request


@pytest.mark.unit
def test_global_llm_budget_default_remains_eight() -> None:
    assert Settings.model_fields["agent_max_llm_calls"].default == 8
