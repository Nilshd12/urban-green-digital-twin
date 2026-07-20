"""AGT-016 offline discovery and contract tests for the ADK Web adapter."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from google.adk.agents import BaseAgent, InvocationContext, LlmAgent
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.events import Event as AdkEvent
from google.adk.runners import RunConfig
from google.genai import errors as genai_errors
from google.genai import types

from urban_green_digital_twin.agent_cli import build_parser, normalized_request_from_args
from urban_green_digital_twin.agents import session as session_module
from urban_green_digital_twin.agents.factory import load_role_prompt
from urban_green_digital_twin.agents.metric_payloads import ToolResultSchemaError
from urban_green_digital_twin.agents.models import (
    AgentOutputValidationAttempt,
    AgentProvider,
    AnalystMetricMismatchDiagnostic,
    AuditorAssessmentOutput,
    ClimateAssessmentOutput,
    CoordinatorFinalDecision,
    CoordinatorPlanOutput,
    InvalidAgentOutputDiagnostic,
    PlannerProposalOutput,
    PlannerRevisionOutput,
    PlannerTreeOutput,
    ToolResultSchemaDiagnostic,
)
from urban_green_digital_twin.agents.permissions import AgentRole, tools_for_role
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder
from urban_green_digital_twin.agents.structured_output import (
    InvalidAgentOutputError,
    validate_structured_output,
)
from urban_green_digital_twin.agents.workflow import (
    AgentWorkflowService,
    AnalystMetricMismatchError,
)
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.mcp.domain_client import McpToolTimeoutError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _import_adapter_modules() -> tuple[ModuleType, ModuleType, ModuleType]:
    root = str(PROJECT_ROOT)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        adapter_module = importlib.import_module("adk_apps.urban_green_live.agent")
        contracts_module = importlib.import_module("adk_apps.urban_green_live.contracts")
        workflow_module = importlib.import_module("adk_apps.urban_green_live.workflow")
        return adapter_module, contracts_module, workflow_module
    finally:
        if added:
            sys.path.remove(root)


adapter, contracts, adapter_workflow = _import_adapter_modules()
PRESENTATION_PROMPT = contracts.PRESENTATION_PROMPT
TRACE_ROLES = contracts.TRACE_ROLES
TRACE_STEPS = contracts.TRACE_STEPS
ADK_WEB_DEFAULT_MAX_LLM_CALLS = contracts.ADK_WEB_DEFAULT_MAX_LLM_CALLS
ADK_WEB_DEFAULT_MIN_LLM_INTERVAL_SECONDS = contracts.ADK_WEB_DEFAULT_MIN_LLM_INTERVAL_SECONDS
AdkWebSettings = contracts.AdkWebSettings
invocation_output_directory = contracts.invocation_output_directory
load_adk_web_settings = contracts.load_adk_web_settings
normalized_request_from_web_message = contracts.normalized_request_from_web_message
UrbanGreenLiveTraceWorkflow = adapter_workflow.UrbanGreenLiveTraceWorkflow
AdkWebDecisionProvider = adapter_workflow.AdkWebDecisionProvider
DeterministicCoordinatorFinalAgent = adapter_workflow.DeterministicCoordinatorFinalAgent
RunOutputSelector = adapter_workflow._RunOutputSelector
adk_web_run_config = adapter_workflow._adk_web_run_config
build_root_agent = adapter_workflow.build_root_agent
safe_error_code = adapter_workflow._safe_error_code
write_web_failure_diagnostic = adapter_workflow._write_web_failure_diagnostic
TraceBridge = adapter_workflow._TraceBridge
TraceMcpAgentGateway = adapter_workflow.TraceMcpAgentGateway
AdkWebModelRateLimiter = adapter_workflow.AdkWebModelRateLimiter
InvocationRateLimiterRegistry = adapter_workflow._InvocationRateLimiterRegistry
find_model_rate_limit = adapter_workflow._find_model_rate_limit


def _planner_payload() -> dict[str, object]:
    proposal = ScriptedDecisionProvider().proposal(guided=True)
    return PlannerProposalOutput(
        trees=tuple(
            PlannerTreeOutput(
                position=tree.position,
                species=tree.species,
                evidence_summary=tree.evidence_summary,
            )
            for tree in proposal.trees
        ),
        evidence_summary=proposal.evidence_summary,
        assumptions=proposal.assumptions,
    ).model_dump(mode="json")


def _function_call_event(
    *,
    author: str,
    call_id: str,
    payload: dict[str, object],
) -> AdkEvent:
    return AdkEvent(
        author=author,
        invocation_id="offline-invocation",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id=call_id,
                        name="set_model_response",
                        args=payload,
                    )
                )
            ],
        ),
    )


def _function_response_event(
    *,
    author: str,
    call_id: str,
    response: dict[str, object],
) -> AdkEvent:
    return AdkEvent(
        author=author,
        invocation_id="offline-invocation",
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call_id,
                        name="set_model_response",
                        response=response,
                    )
                )
            ],
        ),
    )


def _text_event(*, author: str, text: str) -> AdkEvent:
    return AdkEvent(
        author=author,
        invocation_id="offline-invocation",
        content=types.Content(role="model", parts=[types.Part(text=text)]),
    )


class _OfflineAdkWebProvider(AdkWebDecisionProvider):
    def __init__(self, values: list[object]) -> None:
        self.settings = Settings(_env_file=None)
        self.project_root = PROJECT_ROOT
        self.event_callback = None
        self.llm_call_count = 0
        self.last_diagnostic = None
        self.last_serialization_diagnostic = None
        self.model_name = "gemini-offline-test"
        self._current_role = None
        self._current_schema = None
        self._validation_attempts = 0
        self._invocation_context = SimpleNamespace(invocation_id="offline-invocation")
        self._values = iter(values)
        self.prompts: list[str] = []

    def _next_agent(
        self,
        role: AgentRole,
        schema: type[Any],
    ) -> LlmAgent:
        del role, schema
        return SimpleNamespace(tools=[object()])  # type: ignore[return-value]

    async def _run_agent(
        self,
        agent: LlmAgent,
        schema: type[Any],
        prompt: str,
    ) -> object:
        del agent, schema
        self.llm_call_count += 1
        self.prompts.append(prompt)
        return next(self._values)


@pytest.mark.unit
def test_adapter_exports_real_root_agent_workflow() -> None:
    assert isinstance(adapter.root_agent, BaseAgent)
    assert isinstance(adapter.root_agent, UrbanGreenLiveTraceWorkflow)
    assert adapter.root_agent.name == "urban_green_live_workflow"


@pytest.mark.unit
def test_trace_contains_four_roles_and_seven_clear_agent_nodes() -> None:
    assert {
        AgentRole.COORDINATOR,
        AgentRole.URBAN_PLANNER,
        AgentRole.AUDITOR,
        AgentRole.CLIMATE_ANALYST,
    } == TRACE_ROLES
    assert [step.agent_name for step in TRACE_STEPS] == [
        "coordinator_plan",
        "urban_planner_initial",
        "auditor_initial",
        "urban_planner_revision",
        "auditor_approval",
        "climate_analyst",
        "coordinator_final",
    ]
    assert [agent.name for agent in adapter.root_agent.sub_agents] == [
        step.agent_name for step in TRACE_STEPS
    ]
    assert all(isinstance(agent, LlmAgent) for agent in adapter.root_agent.sub_agents[:-1])
    assert isinstance(
        adapter.root_agent.sub_agents[-1],
        DeterministicCoordinatorFinalAgent,
    )


@pytest.mark.unit
def test_trace_agents_reuse_role_prompts_tool_rights_and_output_schemas() -> None:
    expected_schemas = [
        CoordinatorPlanOutput,
        PlannerProposalOutput,
        AuditorAssessmentOutput,
        PlannerRevisionOutput,
        AuditorAssessmentOutput,
        ClimateAssessmentOutput,
        CoordinatorFinalDecision,
    ]
    for step, node, schema in zip(
        TRACE_STEPS,
        adapter.root_agent.sub_agents,
        expected_schemas,
        strict=True,
    ):
        assert step.output_schema is schema
        if step.transport == "deterministic":
            assert isinstance(node, DeterministicCoordinatorFinalAgent)
            assert step.tool_names == ()
            assert not isinstance(node, LlmAgent)
            continue
        assert isinstance(node, LlmAgent)
        assert node.instruction == load_role_prompt(step.role)
        assert step.tool_names == tools_for_role(step.role)
        assert node.output_schema is schema
        assert len(node.tools) == 1


@pytest.mark.unit
def test_agt_020_024_cli_live_and_adk_web_share_domain_conversions() -> None:
    assert session_module.AgentWorkflowService is AgentWorkflowService
    assert adapter_workflow.AgentWorkflowService is AgentWorkflowService
    assert "_complete_planner_output" in AgentWorkflowService._initial_proposal.__code__.co_names
    assert "_merge_planner_revision_output" in AgentWorkflowService._revision.__code__.co_names
    assert "_auditor_output_from_tool" in AgentWorkflowService._audit.__code__.co_names
    assert "from_output" in AgentWorkflowService._audit.__code__.co_names
    assert "from_output" in AgentWorkflowService._analyze.__code__.co_names


@pytest.mark.unit
def test_guided_trace_has_rejection_revision_and_second_audit() -> None:
    names = [step.agent_name for step in TRACE_STEPS]
    assert names.index("auditor_initial") < names.index("urban_planner_revision")
    assert names.index("urban_planner_revision") < names.index("auditor_approval")
    assert names.index("auditor_approval") < names.index("climate_analyst")


@pytest.mark.unit
def test_adk_web_classifies_and_writes_safe_analyst_metric_mismatch(
    tmp_path: Path,
) -> None:
    provider = _OfflineAdkWebProvider([])
    diagnostic = AnalystMetricMismatchDiagnostic(
        field="layout_score",
        tool_value=0.2081667857699924,
        model_value=0.0,
        tool_source="evaluate_tree_layout:objective.total_score",
    )
    error = AnalystMetricMismatchError(diagnostic)

    assert safe_error_code(error) == "ANALYST_METRIC_MISMATCH"
    write_web_failure_diagnostic(
        tmp_path,
        provider,
        error_code="ANALYST_METRIC_MISMATCH",
        error=error,
    )

    payload = json.loads((tmp_path / "analyst_metric_mismatch.json").read_text("utf-8"))
    assert payload == diagnostic.model_dump(mode="json")
    assert set(payload) == {
        "error_code",
        "field",
        "tool_value",
        "model_value",
        "tool_source",
        "workflow_phase",
        "role",
        "raw_response_stored",
    }


@pytest.mark.unit
def test_successful_set_model_response_is_authoritative_over_later_text() -> None:
    payload = _planner_payload()
    selector = RunOutputSelector(
        agent_name="urban_planner_initial",
        schema=PlannerProposalOutput,
    )
    selector.observe(
        _function_call_event(
            author="urban_planner_initial",
            call_id="planner-output",
            payload=payload,
        )
    )
    selector.observe(
        _function_response_event(
            author="urban_planner_initial",
            call_id="planner-output",
            response=payload,
        )
    )
    selector.observe(
        _text_event(
            author="urban_planner_initial",
            text="Die initiale Planung wurde erfolgreich abgeschlossen.",
        )
    )

    assert selector.result() == PlannerProposalOutput.model_validate(payload)


@pytest.mark.unit
def test_plain_text_without_structured_result_remains_json_invalid() -> None:
    selector = RunOutputSelector(
        agent_name="urban_planner_initial",
        schema=PlannerProposalOutput,
    )
    selector.observe(
        _text_event(
            author="urban_planner_initial",
            text="Die initiale Planung wurde erfolgreich abgeschlossen.",
        )
    )

    with pytest.raises(json.JSONDecodeError):
        validate_structured_output(PlannerProposalOutput, selector.result())


@pytest.mark.unit
def test_final_json_text_is_fallback_only_without_successful_set_response() -> None:
    payload = _planner_payload()
    selector = RunOutputSelector(
        agent_name="urban_planner_initial",
        schema=PlannerProposalOutput,
    )
    selector.observe(
        _text_event(
            author="urban_planner_initial",
            text=json.dumps(payload, ensure_ascii=False),
        )
    )

    assert validate_structured_output(PlannerProposalOutput, selector.result()) == (
        PlannerProposalOutput.model_validate(payload)
    )


@pytest.mark.unit
def test_failed_or_unpaired_set_model_response_is_not_authoritative() -> None:
    payload = _planner_payload()
    selector = RunOutputSelector(
        agent_name="urban_planner_initial",
        schema=PlannerProposalOutput,
    )
    selector.observe(
        _function_call_event(
            author="urban_planner_initial",
            call_id="failed-output",
            payload=payload,
        )
    )
    selector.observe(
        _function_response_event(
            author="urban_planner_initial",
            call_id="failed-output",
            response={"error": "schema validation failed"},
        )
    )
    selector.observe(
        _function_response_event(
            author="urban_planner_initial",
            call_id="never-called",
            response=payload,
        )
    )
    selector.observe(
        _text_event(
            author="urban_planner_initial",
            text="Nur eine Zusammenfassung.",
        )
    )

    assert selector.structured_output is None
    assert selector.result() == "Nur eine Zusammenfassung."


@pytest.mark.unit
def test_set_model_response_requires_matching_call_id_name_and_agent() -> None:
    payload = _planner_payload()
    selector = RunOutputSelector(
        agent_name="urban_planner_initial",
        schema=PlannerProposalOutput,
    )
    selector.observe(
        _function_call_event(
            author="another_agent",
            call_id="foreign-output",
            payload=payload,
        )
    )
    selector.observe(
        _function_response_event(
            author="another_agent",
            call_id="foreign-output",
            response=payload,
        )
    )
    selector.observe(
        _function_response_event(
            author="urban_planner_initial",
            call_id="foreign-output",
            response=payload,
        )
    )
    selector.observe(
        _text_event(
            author="urban_planner_initial",
            text="Local fallback.",
        )
    )

    assert selector.structured_output is None
    assert selector.result() == "Local fallback."


@pytest.mark.unit
def test_planner_repair_prompt_requires_complete_set_model_response_without_prose() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="urban_planner",
        model_name="gemini-offline-test",
        expected_schema="PlannerProposalOutput",
        error_types=("json_invalid",),
        field_paths=("$",),
        invalid_value_summaries={},
        response_preview="Die initiale Planung wurde erfolgreich abgeschlossen.",
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )

    prompt = LiveDecisionProvider._repair_prompt("Original planner task.", diagnostic)

    assert "complete PlannerProposalOutput JSON object" in prompt
    assert "through set_model_response" in prompt
    assert "every required PlannerProposalOutput field" in prompt
    assert "Do not return an explanation" in prompt
    assert "Markdown" in prompt
    assert "German or English prose" in prompt
    assert "or a summary" in prompt
    assert "Do not add workflow actions" in prompt
    assert "no further steps are required" in prompt
    assert "The Auditor decides" in prompt


@pytest.mark.unit
def test_planner_revision_repair_prompt_requires_complete_partial_object() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="urban_planner",
        model_name="gemini-offline-test",
        expected_schema="PlannerRevisionOutput",
        error_types=("missing",),
        field_paths=("$.correction_request_id",),
        invalid_value_summaries={},
        response_preview='{"replacements": []}',
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )

    prompt = LiveDecisionProvider._repair_prompt("Original revision task.", diagnostic)

    assert "complete PlannerRevisionOutput JSON object" in prompt
    assert "correction_request_id" in prompt
    assert "complete replacements list" in prompt
    assert "Auditor-provided rejected_tree_id" in prompt
    assert "lone corrected field" in prompt
    assert "Do not return accepted trees" in prompt


@pytest.mark.unit
@pytest.mark.asyncio
async def test_planner_single_repair_accepts_valid_structured_result_and_counts_call() -> None:
    payload = _planner_payload()
    provider = _OfflineAdkWebProvider(
        [
            "Die initiale Planung wurde erfolgreich abgeschlossen.",
            payload,
        ]
    )

    result = await provider.decide(
        AgentRole.URBAN_PLANNER,
        PlannerProposalOutput,
        "Create the initial proposal.",
        session_id="offline-session",
        invocation_id="offline-invocation",
    )

    assert result == PlannerProposalOutput.model_validate(payload)
    assert provider.llm_call_count == 2
    assert len(provider.prompts) == 2
    assert "through set_model_response" in provider.prompts[1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_planner_second_plain_text_fails_after_exactly_one_repair() -> None:
    provider = _OfflineAdkWebProvider(
        [
            "Die initiale Planung wurde erfolgreich abgeschlossen.",
            "The initial planning is complete.",
        ]
    )

    with pytest.raises(InvalidAgentOutputError) as captured:
        await provider.decide(
            AgentRole.URBAN_PLANNER,
            PlannerProposalOutput,
            "Create the initial proposal.",
            session_id="offline-session",
            invocation_id="offline-invocation",
        )

    assert provider.llm_call_count == 2
    assert len(provider.prompts) == 2
    assert captured.value.diagnostic.validation_attempts == 2
    assert captured.value.diagnostic.repair_attempts == 1
    assert captured.value.diagnostic.initial_validation_error is not None
    assert captured.value.diagnostic.initial_validation_error.error_types == ("json_invalid",)
    assert captured.value.diagnostic.repair_validation_error is not None
    assert captured.value.diagnostic.repair_validation_error.error_types == ("json_invalid",)


@pytest.mark.unit
def test_agt_019_adk_web_persists_both_safe_validation_attempts(tmp_path: Path) -> None:
    provider = _OfflineAdkWebProvider([])
    provider.last_diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="urban_planner",
        model_name="gemini-offline-test",
        expected_schema="PlannerProposalOutput",
        error_types=("json_invalid",),
        field_paths=("$",),
        response_preview="repair preview",
        validation_attempts=2,
        repair_attempts=1,
        native_output_schema=True,
        initial_validation_error=AgentOutputValidationAttempt(
            error_types=("literal_error",),
            field_paths=("$.next_requested_action",),
            response_preview="initial preview",
        ),
        repair_validation_error=AgentOutputValidationAttempt(
            error_types=("json_invalid",),
            field_paths=("$",),
            response_preview="repair preview",
        ),
    )

    write_web_failure_diagnostic(tmp_path, provider)

    artifact = json.loads((tmp_path / "invalid_agent_output.json").read_text(encoding="utf-8"))
    assert artifact["agent_role"] == "urban_planner"
    assert artifact["expected_schema"] == "PlannerProposalOutput"
    assert artifact["initial_validation_error"]["field_paths"] == ["$.next_requested_action"]
    assert artifact["repair_validation_error"]["error_types"] == ["json_invalid"]
    assert "raw_response" not in artifact


@pytest.mark.unit
def test_agt_023_adk_limit_exception_is_classified_through_wrapped_cause() -> None:
    try:
        try:
            raise LlmCallsLimitExceededError("Max number of llm calls limit of `12` exceeded")
        except LlmCallsLimitExceededError as limit_error:
            raise RuntimeError("outer ADK agent failure") from limit_error
    except RuntimeError as wrapped:
        assert safe_error_code(wrapped) == "LLM_CALL_LIMIT"


@pytest.mark.unit
def test_agt_023_limit_artifact_contains_only_safe_bounded_context(tmp_path: Path) -> None:
    provider = _OfflineAdkWebProvider([])
    provider.llm_call_count = 12
    provider._current_role = AgentRole.AUDITOR
    provider._current_agent_name = "auditor_approval"

    write_web_failure_diagnostic(
        tmp_path,
        provider,
        error_code="LLM_CALL_LIMIT",
        configured_limit=12,
    )

    artifact = json.loads((tmp_path / "llm_call_limit.json").read_text(encoding="utf-8"))
    assert artifact == {
        "error_code": "LLM_CALL_LIMIT",
        "configured_limit": 12,
        "consumed_calls": 12,
        "role": "auditor",
        "workflow_phase": "auditor_approval",
    }
    serialized = json.dumps(artifact).casefold()
    assert "prompt" not in serialized
    assert "response" not in serialized
    assert "secret" not in serialized
    assert "thought" not in serialized


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_zero_interval_never_sleeps() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    limiter = AdkWebModelRateLimiter(
        0,
        clock=lambda: 10.0,
        sleep=fake_sleep,
    )
    await limiter.wait_before_model("coordinator_plan")
    await limiter.wait_before_model("urban_planner_initial")

    assert sleeps == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_fifteen_second_interval_uses_monotonic_and_asyncio_sleep(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = 100.0
    monotonic_calls = 0
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        nonlocal monotonic_calls
        monotonic_calls += 1
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(adapter_workflow.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(adapter_workflow.asyncio, "sleep", fake_sleep)
    limiter = AdkWebModelRateLimiter(15)

    await limiter.wait_before_model("coordinator_plan")
    await limiter.wait_before_model("urban_planner_initial")

    assert sleeps == [15.0]
    assert monotonic_calls == 3
    assert (
        "Rate limiter: waiting 15.0 seconds before urban_planner_initial" in capsys.readouterr().out
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_all_agent_callbacks_share_one_invocation_limiter() -> None:
    now = 200.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = AdkWebModelRateLimiter(15, clock=fake_clock, sleep=fake_sleep)
    registry = InvocationRateLimiterRegistry()
    registry.register("shared-invocation", limiter)

    llm_steps = [step for step in TRACE_STEPS if step.transport == "set_model_response"]
    for step in llm_steps:
        await registry.before_model_callback(
            SimpleNamespace(
                invocation_id="shared-invocation",
                agent_name=step.agent_name,
            ),
            object(),
        )

    assert sleeps == [15.0] * (len(llm_steps) - 1)
    registry.unregister("shared-invocation")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_lock_serializes_concurrent_model_request_starts() -> None:
    now = 250.0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = AdkWebModelRateLimiter(15, clock=lambda: now, sleep=fake_sleep)
    await limiter.wait_before_model("coordinator_plan")
    await asyncio.gather(
        limiter.wait_before_model("urban_planner_initial"),
        limiter.wait_before_model("auditor_initial"),
    )

    assert sleeps == [15.0, 15.0]


@pytest.mark.unit
def test_agt_027_registered_nodes_share_callback_but_mcp_gateway_has_no_limiter() -> None:
    callbacks = [
        agent.before_model_callback
        for agent in adapter.root_agent.sub_agents
        if isinstance(agent, LlmAgent)
    ]
    callback_owners = {id(callback.__self__) for callback in callbacks}

    assert len(callbacks) == 6
    assert len(callback_owners) == 1
    assert all(
        callback.__self__ is adapter_workflow._INVOCATION_RATE_LIMITERS for callback in callbacks
    )
    assert "rate_limiter" not in inspect.signature(TraceMcpAgentGateway.__init__).parameters


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_repair_model_start_is_rate_limited_like_initial_start() -> None:
    now = 300.0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = AdkWebModelRateLimiter(15, clock=lambda: now, sleep=fake_sleep)
    await limiter.wait_before_model("urban_planner_initial")
    await limiter.wait_before_model("urban_planner_initial")

    assert sleeps == [15.0]


def _resource_exhausted_error(*, retry_delay: object = "51s") -> genai_errors.ClientError:
    return genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    }
                ],
            }
        },
    )


@pytest.mark.unit
def test_agt_027_http_429_and_nested_retry_after_are_classified_safely() -> None:
    try:
        try:
            raise _resource_exhausted_error(retry_delay={"seconds": 51, "nanos": 250_000_000})
        except genai_errors.ClientError as rate_error:
            raise RuntimeError("wrapped model transport failure") from rate_error
    except RuntimeError as wrapped:
        assert safe_error_code(wrapped) == "MODEL_RATE_LIMIT"
        info = find_model_rate_limit(wrapped)

    assert info is not None
    assert info.retry_after_seconds == 51.25


@pytest.mark.unit
def test_agt_027_model_rate_limit_artifact_is_bounded_and_redacted(
    tmp_path: Path,
) -> None:
    provider = _OfflineAdkWebProvider([])
    provider.llm_call_count = 8
    provider._current_role = AgentRole.COORDINATOR
    provider._current_agent_name = "coordinator_final"

    write_web_failure_diagnostic(
        tmp_path,
        provider,
        error_code="MODEL_RATE_LIMIT",
        configured_min_interval_seconds=15,
        error=_resource_exhausted_error(),
    )

    artifact = json.loads((tmp_path / "model_rate_limit.json").read_text("utf-8"))
    assert artifact == {
        "error_code": "MODEL_RATE_LIMIT",
        "model": "gemini-offline-test",
        "role": "coordinator",
        "workflow_phase": "coordinator_final",
        "configured_min_interval_seconds": 15.0,
        "consumed_llm_calls": 8,
        "retry_after_seconds": 51.0,
    }
    serialized = json.dumps(artifact).casefold()
    assert "prompt" not in serialized
    assert "response" not in serialized
    assert "secret" not in serialized
    assert "thought" not in serialized


@pytest.mark.unit
def test_agt_029_tool_result_schema_error_is_classified_and_persisted_safely(
    tmp_path: Path,
) -> None:
    provider = _OfflineAdkWebProvider([])
    error = ToolResultSchemaError(
        ToolResultSchemaDiagnostic(
            tool_name="simulate_temperature",
            field_path="$.metrics.mean_surface_temperature_12_18_c",
            expected_type="finite JSON number",
            actual_type="string",
            value_preview="<redacted string length=40>",
            workflow_phase="analysis",
        )
    )

    assert safe_error_code(error) == "TOOL_RESULT_SCHEMA_ERROR"
    write_web_failure_diagnostic(
        tmp_path,
        provider,
        error_code="TOOL_RESULT_SCHEMA_ERROR",
        error=error,
    )

    artifact = json.loads((tmp_path / "tool_result_schema_error.json").read_text("utf-8"))
    assert artifact == {
        "error_code": "TOOL_RESULT_SCHEMA_ERROR",
        "tool_name": "simulate_temperature",
        "field_path": "$.metrics.mean_surface_temperature_12_18_c",
        "expected_type": "finite JSON number",
        "actual_type": "string",
        "value_preview": "<redacted string length=40>",
        "workflow_phase": "analysis",
        "raw_response_stored": False,
    }
    serialized = json.dumps(artifact).casefold()
    assert "prompt" not in serialized
    assert "secret" not in serialized
    assert "thought" not in serialized


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_027_rate_limit_does_not_retry_entire_agent_or_workflow() -> None:
    error = _resource_exhausted_error()

    class _RateLimitedProvider(_OfflineAdkWebProvider):
        calls = 0

        async def _run_agent(
            self,
            agent: LlmAgent,
            schema: type[Any],
            prompt: str,
        ) -> object:
            del agent, schema, prompt
            self.calls += 1
            raise error

    provider = _RateLimitedProvider([])
    with pytest.raises(genai_errors.ClientError):
        await provider.decide(
            AgentRole.COORDINATOR,
            CoordinatorPlanOutput,
            "Offline rate-limit test.",
            session_id="offline-session",
            invocation_id="offline-invocation",
        )

    assert provider.calls == 1


@pytest.mark.unit
def test_agt_025_adk_web_gateway_uses_shared_tool_specific_timeouts(tmp_path: Path) -> None:
    recorder = WorkflowEventRecorder(
        "adk-web-timeout",
        tmp_path,
        AgentProvider.LIVE_GEMINI,
        "offline-session",
        "offline-invocation",
        terminal=False,
    )
    gateway = TraceMcpAgentGateway(
        recorder,
        timeout_seconds=10,
        optimizer_timeout_seconds=60,
        startup_timeout_seconds=15,
        invocation_id="offline-invocation",
        bridge=TraceBridge(),
    )

    assert gateway.timeout_for_tool("validate_tree_layout") == 10
    assert gateway.timeout_for_tool("optimize_tree_layout") == 60


@pytest.mark.unit
def test_agt_025_mcp_timeout_is_classified_and_persisted_safely(tmp_path: Path) -> None:
    provider = _OfflineAdkWebProvider([])
    error = McpToolTimeoutError(
        tool_name="optimize_tree_layout",
        configured_timeout_seconds=60,
        elapsed_seconds=60.02,
        workflow_phase="deterministic_reference",
        role="technical_workflow",
    )

    assert safe_error_code(error) == "MCP_TOOL_TIMEOUT"
    write_web_failure_diagnostic(
        tmp_path,
        provider,
        error_code="MCP_TOOL_TIMEOUT",
        error=error,
    )

    artifact = json.loads((tmp_path / "mcp_tool_timeout.json").read_text(encoding="utf-8"))
    assert artifact == {
        "error_code": "MCP_TOOL_TIMEOUT",
        "tool_name": "optimize_tree_layout",
        "configured_timeout_seconds": 60.0,
        "elapsed_seconds": 60.02,
        "workflow_phase": "deterministic_reference",
        "role": "technical_workflow",
    }
    serialized = json.dumps(artifact).casefold()
    assert "prompt" not in serialized
    assert "response" not in serialized
    assert "secret" not in serialized
    assert "thought" not in serialized


@pytest.mark.unit
def test_presentation_prompt_builds_cli_equivalent_guided_request() -> None:
    request = normalized_request_from_web_message(PRESENTATION_PROMPT)
    assert request.scenario_id == "demo-city-square"
    assert request.tree_count == 6
    assert request.budget_units == 30_000
    assert request.workflow.value == "guided"
    assert request.max_revisions == 2
    assert request.user_request == PRESENTATION_PROMPT

    padded_prompt = f"  {PRESENTATION_PROMPT}  "
    assert normalized_request_from_web_message(padded_prompt).user_request == padded_prompt

    with pytest.raises(ValueError, match="ADK_WEB_REQUEST_INVALID"):
        normalized_request_from_web_message("Run something else.")


@pytest.mark.unit
def test_invocation_output_directories_are_unique_and_confined() -> None:
    first = invocation_output_directory(
        PROJECT_ROOT,
        session_id="session-a",
        invocation_id="invocation-1",
    )
    second = invocation_output_directory(
        PROJECT_ROOT,
        session_id="session-a",
        invocation_id="invocation-2",
    )
    run_root = (PROJECT_ROOT / "runs" / "adk-web").resolve()
    assert first != second
    assert run_root in first.parents
    assert run_root in second.parents
    assert not first.exists()
    assert not second.exists()


@pytest.mark.unit
def test_adapter_is_live_only_bounded_and_contains_no_secret_or_cli_subprocess() -> None:
    adapter_dir = PROJECT_ROOT / "adk_apps" / "urban_green_live"
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(adapter_dir.glob("*.py"))
    )
    assert ADK_WEB_DEFAULT_MAX_LLM_CALLS == 12
    assert Settings.model_fields["agent_max_llm_calls"].default == 8
    assert "load_settings(AppMode.LIVE)" in source
    assert "scripted_demo" not in source
    assert "subprocess" not in source
    assert "urban-green-agents" not in source
    assert "GOOGLE_API_KEY" not in source
    assert "AIza" not in source


@pytest.mark.unit
def test_agt_023_adk_web_limit_defaults_to_twelve_without_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ADK_WEB_MAX_LLM_CALLS", raising=False)
    monkeypatch.delenv("ADK_WEB_MIN_LLM_INTERVAL_SECONDS", raising=False)

    settings = load_adk_web_settings(env_file=None)
    root = build_root_agent(settings)

    assert settings.max_llm_calls == 12
    assert settings.min_llm_interval_seconds == 15
    assert root.configured_llm_call_limit == 12
    assert root.configured_min_llm_interval_seconds == 15
    assert ADK_WEB_DEFAULT_MIN_LLM_INTERVAL_SECONDS == 15


@pytest.mark.unit
def test_agt_023_explicit_process_environment_overrides_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "adk-web.env"
    env_file.write_text("ADK_WEB_MAX_LLM_CALLS=7\n", encoding="utf-8")
    monkeypatch.setenv("ADK_WEB_MAX_LLM_CALLS", "12")

    settings = load_adk_web_settings(env_file=env_file)

    assert settings.max_llm_calls == 12


@pytest.mark.unit
def test_agt_027_interval_process_environment_overrides_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "adk-web.env"
    env_file.write_text("ADK_WEB_MIN_LLM_INTERVAL_SECONDS=5\n", encoding="utf-8")
    monkeypatch.setenv("ADK_WEB_MIN_LLM_INTERVAL_SECONDS", "15")

    settings = load_adk_web_settings(env_file=env_file)

    assert settings.min_llm_interval_seconds == 15


@pytest.mark.unit
@pytest.mark.parametrize("value", ["", "0", "21", "12.5", "unbounded"])
def test_agt_023_invalid_adk_web_limits_fail_with_clear_startup_error(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("ADK_WEB_MAX_LLM_CALLS", value)

    with pytest.raises(
        RuntimeError,
        match=(
            "ADK_WEB_CONFIGURATION_INVALID: ADK_WEB_MAX_LLM_CALLS must be an integer from 1 to 20"
        ),
    ):
        build_root_agent()


@pytest.mark.unit
@pytest.mark.parametrize("value", ["-1", "121", "NaN", "unbounded"])
def test_agt_027_invalid_adk_web_intervals_fail_with_clear_startup_error(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("ADK_WEB_MIN_LLM_INTERVAL_SECONDS", value)

    with pytest.raises(
        RuntimeError,
        match=(
            "ADK_WEB_CONFIGURATION_INVALID: ADK_WEB_MIN_LLM_INTERVAL_SECONDS "
            "must be a number from 0 to 120"
        ),
    ):
        build_root_agent()


@pytest.mark.unit
def test_agt_023_adk_hard_limit_allows_calls_eight_and_nine_but_blocks_thirteen() -> None:
    run_config = adk_web_run_config(None, configured_limit=12)
    context = InvocationContext.model_construct(run_config=run_config)

    for call_number in range(1, 13):
        context.increment_llm_call_count()
        if call_number in {8, 9}:
            assert context.run_config.max_llm_calls == 12

    with pytest.raises(LlmCallsLimitExceededError, match="limit of `12` exceeded"):
        context.increment_llm_call_count()


@pytest.mark.unit
def test_agt_023_existing_run_config_receives_validated_dev_limit() -> None:
    current = RunConfig(max_llm_calls=8)

    configured = adk_web_run_config(current, configured_limit=12)

    assert configured.max_llm_calls == 12
    assert current.max_llm_calls == 8


@pytest.mark.unit
def test_existing_cli_request_contract_remains_unchanged() -> None:
    args = build_parser().parse_args(
        [
            "--mode",
            "live",
            "--workflow",
            "guided",
            "--scenario-id",
            "demo-city-square",
            "--tree-count",
            "6",
            "--budget",
            "30000",
            "--output",
            "runs/cli-contract-offline",
        ]
    )
    request = normalized_request_from_args(args)
    assert request.scenario_id == "demo-city-square"
    assert request.tree_count == 6
    assert request.budget_units == 30_000
    assert args.max_llm_calls == 8


@pytest.mark.unit
def test_adk_web_loader_discovers_and_imports_package_offline() -> None:
    loader = AgentLoader(str(PROJECT_ROOT / "adk_apps"))
    assert "urban_green_live" in loader.list_agents()
    discovered = loader.load_agent("urban_green_live")
    assert isinstance(discovered, BaseAgent)
    assert type(discovered).__name__ == "UrbanGreenLiveTraceWorkflow"
    assert discovered.name == "urban_green_live_workflow"
    assert [agent.name for agent in discovered.sub_agents] == [
        step.agent_name for step in TRACE_STEPS
    ]
