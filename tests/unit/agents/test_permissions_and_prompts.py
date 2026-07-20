"""Least-privilege toolsets and injection-resistant prompt contracts."""

from unittest.mock import MagicMock

import pytest
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from pydantic import BaseModel

from urban_green_digital_twin.agents.factory import create_live_llm_agent, load_role_prompt
from urban_green_digital_twin.agents.models import (
    AuditorAssessmentOutput,
    ClimateAssessmentOutput,
    CoordinatorPlanOutput,
    PlannerProposalOutput,
    PlannerRevisionOutput,
)
from urban_green_digital_twin.agents.permissions import (
    AgentRole,
    UnauthorizedToolError,
    authorize_tool,
    tools_for_role,
)
from urban_green_digital_twin.config import Settings


@pytest.mark.unit
def test_each_role_receives_exactly_its_minimal_tool_names() -> None:
    assert set(tools_for_role(AgentRole.URBAN_PLANNER)) == {
        "load_scenario",
        "get_map_state",
        "detect_heat_islands",
        "propose_candidate_cells",
    }
    assert set(tools_for_role(AgentRole.AUDITOR)) == {
        "get_map_state",
        "validate_tree_layout",
    }
    assert set(tools_for_role(AgentRole.CLIMATE_ANALYST)) == {
        "simulate_temperature",
        "evaluate_tree_layout",
        "compare_scenarios",
    }
    assert set(tools_for_role(AgentRole.COORDINATOR)) == {
        "load_scenario",
        "compare_scenarios",
        "export_results",
    }
    with pytest.raises(UnauthorizedToolError, match="UNAUTHORIZED_TOOL"):
        authorize_tool(AgentRole.URBAN_PLANNER, "validate_tree_layout")


@pytest.mark.unit
@pytest.mark.parametrize(
    "role",
    [
        AgentRole.COORDINATOR,
        AgentRole.URBAN_PLANNER,
        AgentRole.AUDITOR,
        AgentRole.CLIMATE_ANALYST,
    ],
)
def test_prompts_forbid_fake_values_constraint_bypass_and_thinking(role: AgentRole) -> None:
    prompt = load_role_prompt(role).casefold()
    assert "erfinden" in prompt
    assert "constraint" in prompt or "harten" in prompt
    assert "gedankengänge" in prompt
    assert "web" in prompt
    assert "json-objekt" in prompt
    assert "markdown-codeblöcke" in prompt
    assert "keine einleitung" in prompt
    assert "keine erklärung" in prompt
    assert "exakte feldnamen" in prompt
    assert "enum-werte" in prompt
    assert "keine zusätzlichen felder" in prompt


@pytest.mark.unit
@pytest.mark.parametrize(
    ("role", "schema"),
    [
        (AgentRole.COORDINATOR, CoordinatorPlanOutput),
        (AgentRole.URBAN_PLANNER, PlannerProposalOutput),
        (AgentRole.URBAN_PLANNER, PlannerRevisionOutput),
        (AgentRole.AUDITOR, AuditorAssessmentOutput),
        (AgentRole.CLIMATE_ANALYST, ClimateAssessmentOutput),
    ],
)
def test_create_live_llm_agent_uses_call_specific_output_schema(
    role: AgentRole,
    schema: type[BaseModel],
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
    )
    mock_toolset = MagicMock(spec=McpToolset)

    agent = create_live_llm_agent(
        role=role,
        output_schema=schema,
        toolset=mock_toolset,
        settings=settings,
    )
    assert agent.name == role.value
    assert agent.output_schema is schema
    assert agent.generate_content_config.temperature == 0.2
    assert agent.generate_content_config.max_output_tokens == settings.agent_max_output_tokens

    # Verify response_schema / response_mime_type is not present or None
    config = agent.generate_content_config
    assert getattr(config, "response_schema", None) is None
    assert getattr(config, "response_json_schema", None) is None
    assert getattr(config, "response_mime_type", None) is None


@pytest.mark.unit
def test_coordinator_prompt_declares_application_owned_deterministic_final() -> None:
    prompt = load_role_prompt(AgentRole.COORDINATOR)
    assert "finale Entscheidung" in prompt
    assert "deterministisch durch die Anwendung" in prompt
    assert "`CoordinatorFinalAssessmentOutput`" not in prompt


@pytest.mark.unit
def test_auditor_prompt_assigns_technical_timestamps_to_application() -> None:
    prompt = load_role_prompt(AgentRole.AUDITOR)
    assert "`AuditorAssessmentOutput`" in prompt
    assert "nur `assessment_summary`, `evidence_summary` und `assumptions`" in prompt
    assert "keine Proposal-, Tool-, Correction- oder Tree-IDs" in prompt
    assert "keine Platzhalter" in prompt
    assert "Erzeuge keinen Zeitstempel" in prompt
    assert "durch die Anwendung ergänzt" in prompt


@pytest.mark.unit
def test_climate_prompt_keeps_all_measured_values_application_owned() -> None:
    prompt = load_role_prompt(AgentRole.CLIMATE_ANALYST)
    assert "`ClimateAssessmentOutput`" in prompt
    assert "Domain-Tools aufrufen" in prompt
    assert "Messwerte, Scores oder Differenzen neu berechnen" in prompt
    assert "Zahlen, Einheiten, IDs oder Toolreferenzen ausgeben" in prompt
    assert "Anwendung besitzt und übernimmt alle Messwerte" in prompt


@pytest.mark.unit
def test_planner_prompt_requests_only_decision_output_and_delegates_audit() -> None:
    prompt = load_role_prompt(AgentRole.URBAN_PLANNER)
    assert "`PlannerProposalOutput`" in prompt
    assert "`PlannerRevisionOutput`" in prompt
    assert "akzeptierte Bäume werden nicht wiederholt" in prompt
    assert "noch freie Zellen" in prompt
    assert "`next_requested_action`" in prompt
    assert "Gib keine feste Workflowaktion" in prompt
    assert "keine Requestwerte" in prompt
    assert "Die Auditentscheidung trifft später ausschließlich der Auditor" in prompt
    assert "keine weiteren Schritte erforderlich" in prompt
    assert "kein abschließender Fließtext" in prompt
