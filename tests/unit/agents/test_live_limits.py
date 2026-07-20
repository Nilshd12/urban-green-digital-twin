"""Live-mode configuration and actual model-step limits without API requests."""

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.genai import types
from pydantic import BaseModel

from urban_green_digital_twin.agents.models import (
    AgentOutputValidationAttempt,
    AuditorAssessmentOutput,
    CoordinatorPlan,
    InvalidAgentOutputDiagnostic,
    NormalizedPlanningRequest,
    OutputSerializationDiagnostic,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.providers import live as live_module
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.session import run_agent_workflow, workflow_run_config
from urban_green_digital_twin.agents.structured_output import (
    InvalidAgentOutputError,
    OutputSerializationError,
)
from urban_green_digital_twin.config import Settings


class Decision(BaseModel):
    accepted: bool


class SequenceLlm(BaseLlm):
    model: str = "offline-sequence"
    responses: list[LlmResponse]
    request_count: int = 0

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request, stream
        response = self.responses[self.request_count]
        self.request_count += 1
        yield response


def local_evidence(value: str) -> dict[str, str]:
    """Return deterministic local evidence for the fake ADK tool loop."""
    return {"value": value}


def _tool_loop_agent(model: SequenceLlm, output_schema: type[BaseModel]) -> LlmAgent:
    return LlmAgent(
        name="coordinator",
        model=model,
        instruction="Use the local evidence tool, then return JSON.",
        tools=[local_evidence],
        output_schema=output_schema,
        include_contents="none",
        mode="chat",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


def _tool_call_response() -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="call-1",
                        name="local_evidence",
                        args={"value": "synthetic"},
                    )
                )
            ],
        )
    )


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _structured_response(accepted: object) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="structured-1",
                        name="set_model_response",
                        args={"accepted": accepted},
                    )
                )
            ],
        )
    )


def _structured_payload_response(payload: dict[str, object]) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="structured-auditor",
                        name="set_model_response",
                        args=payload,
                    )
                )
            ],
        )
    )


def _patch_live_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    model: SequenceLlm,
    observed_local_limits: list[int],
) -> AsyncMock:
    toolset = AsyncMock()
    monkeypatch.setattr(live_module, "create_adk_mcp_toolset", lambda *args, **kwargs: toolset)
    monkeypatch.setattr(
        live_module,
        "create_live_llm_agent",
        lambda *args, **kwargs: _tool_loop_agent(model, kwargs["output_schema"]),
    )
    real_runner = Runner

    class CapturingRunner(real_runner):
        async def run_async(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            observed_local_limits.append(kwargs["run_config"].max_llm_calls)
            async for event in super().run_async(*args, **kwargs):
                yield event

    monkeypatch.setattr(live_module, "Runner", CapturingRunner)
    return toolset


@pytest.mark.unit
def test_live_provider_rejects_non_gemini_model_without_fallback() -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        gemini_model="other-model",
    )
    with pytest.raises(ValueError, match="INVALID_MODEL"):
        LiveDecisionProvider(settings, project_root=Path.cwd())


@pytest.mark.unit
def test_outer_workflow_run_config_uses_global_setting() -> None:
    settings = Settings(_env_file=None, agent_max_llm_calls=8)
    assert workflow_run_config(settings).max_llm_calls == 8


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_call_then_final_answer_uses_two_model_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=8,
    )
    model = SequenceLlm(responses=[_tool_call_response(), _structured_response(True)])
    observed_local_limits: list[int] = []
    toolset = _patch_live_dependencies(monkeypatch, model, observed_local_limits)
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    result = await provider.decide(
        AgentRole.COORDINATOR,
        Decision,
        "Use authoritative synthetic evidence.",
        session_id="session",
        invocation_id="invocation",
    )

    assert result == Decision(accepted=True)
    assert model.request_count == 2
    assert provider.llm_call_count == 2
    assert observed_local_limits == [8]
    toolset.close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_auditor_tool_call_then_json_native_structured_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload: dict[str, object] = {
        "assessment_summary": "Alle harten Regeln sind erfüllt.",
        "evidence_summary": "Das synthetische Toolresultat enthält keine Verstöße.",
        "assumptions": ["Offline-Test."],
    }
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=8,
    )
    model = SequenceLlm(responses=[_tool_call_response(), _structured_payload_response(payload)])
    _patch_live_dependencies(monkeypatch, model, [])
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    result = await provider.decide(
        AgentRole.AUDITOR,
        AuditorAssessmentOutput,
        "Use authoritative synthetic audit evidence.",
        session_id="session",
        invocation_id="invocation",
    )

    assert result == AuditorAssessmentOutput.model_validate(payload)
    assert set(AuditorAssessmentOutput.model_fields) == {
        "assessment_summary",
        "evidence_summary",
        "assumptions",
    }
    assert model.request_count == 2
    assert provider.llm_call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_separate_role_runners_share_remaining_global_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=4,
    )
    model = SequenceLlm(
        responses=[
            _tool_call_response(),
            _structured_response(True),
            _tool_call_response(),
            _structured_response(False),
        ]
    )
    observed_local_limits: list[int] = []
    _patch_live_dependencies(monkeypatch, model, observed_local_limits)
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    first = await provider.decide(
        AgentRole.COORDINATOR,
        Decision,
        "First role decision.",
        session_id="session",
        invocation_id="invocation",
    )
    second = await provider.decide(
        AgentRole.AUDITOR,
        Decision,
        "Second role decision.",
        session_id="session",
        invocation_id="invocation",
    )

    assert first.accepted is True
    assert second.accepted is False
    assert model.request_count == 4
    assert provider.llm_call_count == 4
    assert observed_local_limits == [4, 2]
    with pytest.raises(RuntimeError, match="LLM_CALL_LIMIT"):
        await provider.decide(
            AgentRole.CLIMATE_ANALYST,
            Decision,
            "Must not start a third role runner.",
            session_id="session",
            invocation_id="invocation",
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_global_limit_stops_second_tool_loop_model_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=1,
    )
    model = SequenceLlm(responses=[_tool_call_response(), _structured_response(True)])
    observed_local_limits: list[int] = []
    _patch_live_dependencies(monkeypatch, model, observed_local_limits)
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    with pytest.raises(RuntimeError, match="LLM_CALL_LIMIT"):
        await provider.decide(
            AgentRole.COORDINATOR,
            Decision,
            "Use authoritative synthetic evidence.",
            session_id="session",
            invocation_id="invocation",
        )

    assert model.request_count == 1
    assert provider.llm_call_count == 1
    assert observed_local_limits == [1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_call_invalid_schema_then_single_repair_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=8,
    )
    model = SequenceLlm(
        responses=[
            _tool_call_response(),
            _structured_response(["not-a-bool"]),
            _structured_response(True),
        ]
    )
    _patch_live_dependencies(monkeypatch, model, [])
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    result = await provider.decide(
        AgentRole.COORDINATOR,
        Decision,
        "Use authoritative synthetic evidence.",
        session_id="session",
        invocation_id="invocation",
    )

    assert result == Decision(accepted=True)
    assert model.request_count == 3
    assert provider.llm_call_count == 3
    assert provider.last_diagnostic is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_single_repair_produces_safe_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=8,
    )
    model = SequenceLlm(
        responses=[
            _tool_call_response(),
            _structured_response(["still-wrong"]),
            _structured_response({"wrong": "again"}),
        ]
    )
    _patch_live_dependencies(monkeypatch, model, [])
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    with pytest.raises(RuntimeError, match="INVALID_AGENT_OUTPUT") as captured:
        await provider.decide(
            AgentRole.COORDINATOR,
            Decision,
            "Use authoritative synthetic evidence.",
            session_id="session",
            invocation_id="invocation",
        )
    message = str(captured.value)
    assert "role=coordinator" in message
    assert "schema=Decision" in message
    assert "paths=$.accepted" in message
    assert "still-wrong" not in message
    assert model.request_count == 3
    assert provider.last_diagnostic is not None
    assert provider.last_diagnostic.agent_role == "coordinator"
    assert provider.last_diagnostic.expected_schema == "Decision"
    assert provider.last_diagnostic.validation_attempts == 2
    assert provider.last_diagnostic.repair_attempts == 1
    assert provider.last_diagnostic.initial_validation_error is not None
    assert provider.last_diagnostic.initial_validation_error.field_paths == ("$.accepted",)
    assert provider.last_diagnostic.repair_validation_error is not None
    assert provider.last_diagnostic.repair_validation_error.field_paths == ("$.accepted",)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_repair_attempt_cannot_exceed_global_llm_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=2,
    )
    model = SequenceLlm(
        responses=[
            _tool_call_response(),
            _structured_response(["wrong"]),
            _structured_response(True),
        ]
    )
    _patch_live_dependencies(monkeypatch, model, [])
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())

    with pytest.raises(RuntimeError, match="LLM_CALL_LIMIT"):
        await provider.decide(
            AgentRole.COORDINATOR,
            Decision,
            "Use authoritative synthetic evidence.",
            session_id="session",
            invocation_id="invocation",
        )

    assert model.request_count == 2
    assert provider.llm_call_count == 2
    assert provider.last_diagnostic is not None
    assert provider.last_diagnostic.validation_attempts == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_terminal_validation_failure_writes_safe_run_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret = "phase-five-canary-secret-never-real"
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="coordinator",
        model_name="gemini-3.5-flash",
        expected_schema="CoordinatorPlan",
        error_types=("missing",),
        field_paths=("$.request_id",),
        response_preview=f"invalid [REDACTED] output from {secret}",
        validation_attempts=2,
        repair_attempts=1,
        native_output_schema=True,
        initial_validation_error=AgentOutputValidationAttempt(
            error_types=("missing",),
            field_paths=("$.request_id",),
            response_preview="initial [REDACTED]",
        ),
        repair_validation_error=AgentOutputValidationAttempt(
            error_types=("json_invalid",),
            field_paths=("$",),
            response_preview="repair [REDACTED]",
        ),
    )
    diagnostic = diagnostic.model_copy(
        update={"response_preview": diagnostic.response_preview.replace(secret, "[REDACTED]")}
    )

    async def fail_decision(self: LiveDecisionProvider, *args: Any, **kwargs: Any) -> Any:
        self.last_diagnostic = diagnostic
        raise InvalidAgentOutputError(diagnostic)

    monkeypatch.setattr(LiveDecisionProvider, "decide", fail_decision)
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
    )
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square-v1",
        user_request="Synthetic test request.",
        tree_count=6,
        budget_units=30_000,
    )

    with pytest.raises(RuntimeError, match="INVALID_AGENT_OUTPUT"):
        await run_agent_workflow(
            request,
            settings=settings,
            output=tmp_path,
            terminal_events=False,
        )

    artifact = (tmp_path / "invalid_agent_output.json").read_text(encoding="utf-8")
    assert secret not in artifact
    assert '"expected_schema": "CoordinatorPlan"' in artifact
    assert '"repair_attempts": 1' in artifact
    assert '"initial_validation_error"' in artifact
    assert '"repair_validation_error"' in artifact


@pytest.mark.unit
@pytest.mark.asyncio
async def test_terminal_output_serialization_failure_writes_safe_run_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    diagnostic = OutputSerializationDiagnostic(
        agent_role="auditor",
        expected_schema="AuditorAssessmentOutput",
        unsupported_type="datetime",
        field_path="$.nested.validation_timestamp",
    )

    async def fail_decision(self: LiveDecisionProvider, *args: Any, **kwargs: Any) -> Any:
        self.last_serialization_diagnostic = diagnostic
        raise OutputSerializationError(diagnostic)

    monkeypatch.setattr(LiveDecisionProvider, "decide", fail_decision)
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
    )
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square-v1",
        user_request="Synthetic serialization failure.",
        tree_count=6,
        budget_units=30_000,
    )

    with pytest.raises(RuntimeError, match="OUTPUT_SERIALIZATION_ERROR"):
        await run_agent_workflow(
            request,
            settings=settings,
            output=tmp_path,
            terminal_events=False,
        )

    artifact = (tmp_path / "output_serialization_error.json").read_text(encoding="utf-8")
    assert '"agent_role": "auditor"' in artifact
    assert '"expected_schema": "AuditorAssessmentOutput"' in artifact
    assert '"unsupported_type": "datetime"' in artifact
    assert '"field_path": "$.nested.validation_timestamp"' in artifact
    assert '"raw_response_stored": false' in artifact


@pytest.mark.unit
@pytest.mark.asyncio
async def test_live_llm_call_limit_fails_before_toolset_or_api_creation() -> None:
    settings = Settings(
        _env_file=None,
        app_mode="live",
        google_api_key="test-not-real",
        agent_max_llm_calls=8,
    )
    provider = LiveDecisionProvider(settings, project_root=Path.cwd())
    provider.llm_call_count = 8
    with pytest.raises(RuntimeError, match="LLM_CALL_LIMIT"):
        await provider.decide(
            AgentRole.COORDINATOR,
            CoordinatorPlan,
            "must not execute",
            session_id="session",
            invocation_id="invocation",
        )
