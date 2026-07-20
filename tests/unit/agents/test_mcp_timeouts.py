"""AGT-025 tool-specific local MCP timeout and retry-free workflow tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from urban_green_digital_twin.agents import runtime as runtime_module
from urban_green_digital_twin.agents.models import (
    AgentProvider,
    AuditReport,
    NormalizedPlanningRequest,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import McpAgentGateway, WorkflowEventRecorder
from urban_green_digital_twin.agents.session import run_agent_workflow
from urban_green_digital_twin.agents.workflow import AgentWorkflowService
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.mcp.domain_client import (
    McpToolTimeoutError,
    find_mcp_tool_timeout,
    mcp_timeout_for_tool,
)
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse


def _recorder(tmp_path: Path) -> WorkflowEventRecorder:
    return WorkflowEventRecorder(
        "timeout-test",
        tmp_path,
        AgentProvider.SCRIPTED_DEMO,
        "offline-session",
        "offline-invocation",
        terminal=False,
    )


class _CountingOfflineLiveProvider(LiveDecisionProvider):
    """Live-provider type boundary without constructing ADK or calling Gemini."""

    def __init__(self) -> None:
        self.llm_call_count = 8
        self.decision_count = 0
        self.event_callback = None

    async def decide(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        self.decision_count += 1
        raise AssertionError("MCP timeout must stop before another LLM decision")


@pytest.mark.unit
def test_agt_025_short_tools_keep_normal_timeout_and_optimizer_gets_sixty() -> None:
    assert (
        mcp_timeout_for_tool(
            "load_scenario",
            request_timeout_seconds=10,
            optimizer_timeout_seconds=60,
        )
        == 10
    )
    assert (
        mcp_timeout_for_tool(
            "validate_tree_layout",
            request_timeout_seconds=10,
            optimizer_timeout_seconds=60,
        )
        == 10
    )
    assert (
        mcp_timeout_for_tool(
            "optimize_tree_layout",
            request_timeout_seconds=10,
            optimizer_timeout_seconds=60,
        )
        == 60
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_025_simulated_twenty_second_optimizer_is_allowed_by_sixty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observed: dict[str, float] = {}

    async def fake_roundtrip(
        requests: object,
        *,
        startup_timeout_seconds: float,
        request_timeout_seconds: float,
        optimizer_timeout_seconds: float,
    ) -> tuple[set[str], tuple[ToolResponse, ...]]:
        del requests
        observed.update(
            startup=startup_timeout_seconds,
            request=request_timeout_seconds,
            optimizer=optimizer_timeout_seconds,
        )
        return {"optimize_tree_layout"}, (
            ToolResponse(
                tool_name="optimize_tree_layout",
                ok=True,
                data={"status": "succeeded"},
                duration_ms=20_000,
            ),
        )

    monkeypatch.setattr(runtime_module, "run_domain_roundtrip", fake_roundtrip)
    gateway = McpAgentGateway(
        _recorder(tmp_path),
        timeout_seconds=10,
        optimizer_timeout_seconds=60,
    )

    response = await gateway.call(
        AgentRole.TECHNICAL_WORKFLOW,
        "optimize_tree_layout",
        {"scenario_id": "demo-city-square"},
        phase="deterministic_reference",
    )

    assert response.ok
    assert observed == {"startup": 15.0, "request": 10, "optimizer": 60}
    assert gateway.timeout_for_tool("optimize_tree_layout") == 60
    assert gateway.records[-1].duration_ms == 20_000


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_025_optimizer_timeout_is_contextualized_and_recorded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def timeout_roundtrip(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise McpToolTimeoutError(
            tool_name="optimize_tree_layout",
            configured_timeout_seconds=60,
            elapsed_seconds=60.01,
        )

    monkeypatch.setattr(runtime_module, "run_domain_roundtrip", timeout_roundtrip)
    recorder = _recorder(tmp_path)
    gateway = McpAgentGateway(
        recorder,
        timeout_seconds=10,
        optimizer_timeout_seconds=60,
    )

    with pytest.raises(McpToolTimeoutError, match="MCP_TOOL_TIMEOUT") as captured:
        await gateway.call(
            AgentRole.TECHNICAL_WORKFLOW,
            "optimize_tree_layout",
            {"scenario_id": "demo-city-square"},
            phase="deterministic_reference",
        )

    timeout = find_mcp_tool_timeout(captured.value)
    assert timeout is not None
    assert timeout.tool_name == "optimize_tree_layout"
    assert timeout.configured_timeout_seconds == 60
    assert timeout.workflow_phase == "deterministic_reference"
    assert timeout.role == "technical_workflow"
    assert gateway.records[-1].error_code == "MCP_TOOL_TIMEOUT"
    assert recorder.events[-1].error is not None
    assert recorder.events[-1].error.code == "MCP_TOOL_TIMEOUT"
    assert recorder.events[-1].task_summary == (
        "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten."
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_025_optimizer_timeout_triggers_no_llm_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def timeout_roundtrip(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise McpToolTimeoutError(
            tool_name="optimize_tree_layout",
            configured_timeout_seconds=60,
            elapsed_seconds=60,
        )

    monkeypatch.setattr(runtime_module, "run_domain_roundtrip", timeout_roundtrip)
    provider = _CountingOfflineLiveProvider()
    settings = Settings(_env_file=None)
    service = AgentWorkflowService(
        request=NormalizedPlanningRequest(
            scenario_id="demo-city-square",
            user_request="Offline timeout test.",
            tree_count=6,
            budget_units=30_000,
        ),
        provider=provider,
        settings=settings,
        recorder=_recorder(tmp_path),
        output=tmp_path,
    )
    proposal = ScriptedDecisionProvider().proposal(guided=True, corrected=True)
    planner_audit = AuditReport(
        proposal_id=proposal.proposal_id,
        approved=True,
        tool_result_reference="offline-audit-reference",
        violations=(),
        accepted_positions=tuple(tree.position for tree in proposal.trees),
        rejected_positions=(),
        next_action="climate_analysis",
        assessment_summary="Das Layout ist freigegeben.",
        evidence_summary="Der Offline-Constraint-Test meldet keine Verletzung.",
    )

    with pytest.raises(McpToolTimeoutError, match="MCP_TOOL_TIMEOUT"):
        await service._analyze(proposal, planner_audit)

    assert provider.decision_count == 0
    assert provider.llm_call_count == 8
    assert settings.agent_max_llm_calls == 8


@pytest.mark.unit
def test_agt_025_cli_gateway_uses_validated_shared_timeout_resolution(
    tmp_path: Path,
) -> None:
    settings = Settings(_env_file=None)
    service = AgentWorkflowService(
        request=NormalizedPlanningRequest(
            scenario_id="demo-city-square",
            user_request="Offline gateway contract.",
            tree_count=6,
            budget_units=30_000,
        ),
        provider=ScriptedDecisionProvider(),
        settings=settings,
        recorder=_recorder(tmp_path),
        output=tmp_path,
    )

    assert service.gateway.timeout_for_tool("load_scenario") == 10
    assert service.gateway.timeout_for_tool("optimize_tree_layout") == 60
    assert settings.agent_max_llm_calls == 8


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_025_cli_persists_safe_timeout_artifact_and_demo_stays_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def fail_with_timeout(self: AgentWorkflowService) -> object:
        del self
        raise McpToolTimeoutError(
            tool_name="optimize_tree_layout",
            configured_timeout_seconds=60,
            elapsed_seconds=60.03,
            workflow_phase="deterministic_reference",
            role="technical_workflow",
        )

    monkeypatch.setattr(AgentWorkflowService, "execute", fail_with_timeout)
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Offline CLI timeout artifact.",
        tree_count=6,
        budget_units=30_000,
    )

    with pytest.raises(RuntimeError, match="MCP_TOOL_TIMEOUT"):
        await run_agent_workflow(
            request,
            settings=Settings(_env_file=None),
            output=tmp_path,
            terminal_events=False,
        )

    artifact = json.loads((tmp_path / "mcp_tool_timeout.json").read_text(encoding="utf-8"))
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert artifact["tool_name"] == "optimize_tree_layout"
    assert artifact["configured_timeout_seconds"] == 60
    assert artifact["workflow_phase"] == "deterministic_reference"
    assert artifact["role"] == "technical_workflow"
    assert status["error_code"] == "MCP_TOOL_TIMEOUT"
    assert status["llm_call_count"] == 0
    assert status["message"] == (
        "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten."
    )
