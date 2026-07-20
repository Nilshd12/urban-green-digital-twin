"""Run execution and checksummed agent artifact persistence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from google.adk.runners import RunConfig, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic_core import to_jsonable_python

from urban_green_digital_twin.agents.event_mapper import redacted_adk_event
from urban_green_digital_twin.agents.metric_payloads import find_tool_result_schema_error
from urban_green_digital_twin.agents.models import (
    AgentArtifactRecord,
    AgentProvider,
    AgentRunManifest,
    AgentRunState,
    AgentRunStatus,
    AnalystMetricMismatchDiagnostic,
    McpToolTimeoutDiagnostic,
    NormalizedPlanningRequest,
    ToolResultSchemaDiagnostic,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder, append_jsonl
from urban_green_digital_twin.agents.workflow import (
    AgentWorkflowService,
    UrbanGreenAgentWorkflow,
    WorkflowResult,
    find_analyst_metric_mismatch,
)
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.models import DISCLAIMER
from urban_green_digital_twin.mcp.domain_client import find_mcp_tool_timeout


def workflow_run_config(settings: Settings) -> RunConfig:
    """Build the outer ADK workflow limit from validated application settings."""
    return RunConfig(max_llm_calls=settings.agent_max_llm_calls)


def write_json_atomic(path: Path, value: object) -> None:
    """Write one JSON artifact by same-directory replace."""
    payload = to_jsonable_python(value)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_status(
    output: Path,
    run_id: str,
    provider: AgentProvider,
    state: AgentRunState,
    phase: str,
    message: str,
    *,
    llm_calls: int = 0,
    tool_calls: int = 0,
    revisions: int = 0,
    error_code: str | None = None,
    model: str | None = None,
    session_id: str | None = None,
    workflow: str | None = None,
) -> None:
    write_json_atomic(
        output / "status.json",
        AgentRunStatus(
            run_id=run_id,
            status=state,
            provider=provider,
            model=model,
            session_id=session_id,
            workflow=workflow,
            workflow_phase=phase,
            llm_call_count=llm_calls,
            tool_call_count=tool_calls,
            revision_count=revisions,
            message=message,
            error_code=error_code,
        ),
    )


async def run_agent_workflow(
    request: NormalizedPlanningRequest,
    *,
    settings: Settings,
    output: Path,
    run_id: str | None = None,
    terminal_events: bool = True,
    cancellation_file: Path | None = None,
) -> tuple[WorkflowResult, AgentRunManifest]:
    """Execute custom ADK workflow through Runner and persist all required artifacts."""
    resolved_run_id = run_id or f"agent-{uuid4().hex[:12]}"
    output.mkdir(parents=True, exist_ok=True)
    session_id = f"session-{uuid4().hex[:12]}"
    invocation_id = f"invocation-{uuid4().hex[:12]}"
    provider_kind = (
        AgentProvider.LIVE_GEMINI
        if settings.app_mode.value == "live"
        else AgentProvider.SCRIPTED_DEMO
    )
    recorder = WorkflowEventRecorder(
        resolved_run_id,
        output,
        provider_kind,
        session_id,
        invocation_id,
        terminal=terminal_events,
    )
    write_json_atomic(
        output / "planning_request.json",
        {
            "schema_version": "1.0.0",
            "user_request": request.user_request,
            "disclaimer": DISCLAIMER,
        },
    )
    write_json_atomic(output / "normalized_request.json", request)
    write_status(
        output,
        resolved_run_id,
        provider_kind,
        AgentRunState.STARTING,
        "initialization",
        "Agentenworkflow wird initialisiert",
        model=settings.gemini_model,
        session_id=session_id,
        workflow=request.workflow.value,
    )

    def status_callback(
        state: AgentRunState,
        phase: str,
        message: str,
        llm_calls: int,
        tool_calls: int,
        revisions: int,
    ) -> None:
        write_status(
            output,
            resolved_run_id,
            provider_kind,
            state,
            phase,
            message,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            revisions=revisions,
            model=settings.gemini_model,
            session_id=session_id,
            workflow=request.workflow.value,
        )

    project_root = Path(__file__).resolve().parents[3]
    provider: ScriptedDecisionProvider | LiveDecisionProvider
    if settings.app_mode.value == "live":
        provider = LiveDecisionProvider(settings, project_root=project_root)
    else:
        provider = ScriptedDecisionProvider(project_root / "data/demo/agent_aha_case.json")
    service = AgentWorkflowService(
        request=request,
        provider=provider,
        settings=settings,
        recorder=recorder,
        output=output,
        status_callback=status_callback,
        cancellation_file=cancellation_file,
    )
    workflow = UrbanGreenAgentWorkflow(service)
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="agents",
        user_id="local-user",
        session_id=session_id,
    )
    runner = Runner(
        agent=workflow,
        app_name="agents",
        session_service=session_service,
    )
    effective_run_config = workflow_run_config(settings)
    try:
        async with asyncio.timeout(settings.agent_workflow_timeout_seconds):
            async for event in runner.run_async(
                user_id="local-user",
                session_id=session_id,
                invocation_id=invocation_id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text="Execute the validated local planning request.")],
                ),
                run_config=effective_run_config,
            ):
                if event.author == workflow.name:
                    append_jsonl(
                        output / "adk_events.jsonl",
                        redacted_adk_event(event),
                    )

    except TimeoutError as error:
        write_status(
            output,
            resolved_run_id,
            provider_kind,
            AgentRunState.TIMED_OUT,
            "timeout",
            "Workflow-Gesamtzeit von 240 Sekunden überschritten",
            error_code="WORKFLOW_TIMEOUT",
            model=settings.gemini_model,
            session_id=session_id,
            workflow=request.workflow.value,
        )
        raise RuntimeError("WORKFLOW_TIMEOUT: agent workflow exceeded 240 seconds") from error
    except Exception as error:
        analyst_mismatch = find_analyst_metric_mismatch(error)
        tool_schema_error = find_tool_result_schema_error(error)
        if analyst_mismatch is not None:
            write_json_atomic(
                output / "analyst_metric_mismatch.json",
                AnalystMetricMismatchDiagnostic.model_validate(analyst_mismatch),
            )
        if tool_schema_error is not None:
            write_json_atomic(
                output / "tool_result_schema_error.json",
                ToolResultSchemaDiagnostic.model_validate(tool_schema_error),
            )
        if isinstance(provider, LiveDecisionProvider) and provider.last_diagnostic is not None:
            write_json_atomic(
                output / "invalid_agent_output.json",
                provider.last_diagnostic,
            )
        if (
            isinstance(provider, LiveDecisionProvider)
            and provider.last_serialization_diagnostic is not None
        ):
            write_json_atomic(
                output / "output_serialization_error.json",
                provider.last_serialization_diagnostic,
            )
        tool_timeout = find_mcp_tool_timeout(error)
        if (
            tool_timeout is not None
            and tool_timeout.workflow_phase is not None
            and tool_timeout.role is not None
        ):
            write_json_atomic(
                output / "mcp_tool_timeout.json",
                McpToolTimeoutDiagnostic(
                    tool_name=tool_timeout.tool_name,
                    configured_timeout_seconds=tool_timeout.configured_timeout_seconds,
                    elapsed_seconds=tool_timeout.elapsed_seconds,
                    workflow_phase=tool_timeout.workflow_phase,
                    role=tool_timeout.role,
                ),
            )
        if tool_timeout is not None:
            state = AgentRunState.TIMED_OUT
            phase = tool_timeout.workflow_phase or "timeout"
            message = "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten."
        elif tool_schema_error is not None:
            state = AgentRunState.FAILED
            phase = tool_schema_error.workflow_phase
            message = "Ein lokales Toolresultat entspricht nicht dem erwarteten Schema."
        elif "WORKFLOW_CANCELLED" in str(error):
            state = AgentRunState.CANCELLED
            phase = "failed"
            message = "Agentenworkflow kontrolliert beendet"
        else:
            state = AgentRunState.FAILED
            phase = "failed"
            message = "Agentenworkflow kontrolliert beendet"
        write_status(
            output,
            resolved_run_id,
            provider_kind,
            state,
            phase,
            message,
            llm_calls=provider.llm_call_count if isinstance(provider, LiveDecisionProvider) else 0,
            tool_calls=len(service.gateway.records),
            revisions=sum(
                event.event_type.value == "correction_round_started" for event in recorder.events
            ),
            error_code=(
                "ANALYST_METRIC_MISMATCH"
                if analyst_mismatch is not None
                else (
                    "TOOL_RESULT_SCHEMA_ERROR"
                    if tool_schema_error is not None
                    else (
                        "MCP_TOOL_TIMEOUT"
                        if tool_timeout is not None
                        else str(error).split(":", 1)[0]
                    )
                )
            ),
            model=settings.gemini_model,
            session_id=session_id,
            workflow=request.workflow.value,
        )
        raise
    if workflow.result is None:
        raise RuntimeError("WORKFLOW_FAILED: custom ADK workflow returned no result")
    result = workflow.result
    _write_result_artifacts(output, result, service)
    manifest = _build_manifest(
        output,
        result,
        resolved_run_id,
        provider_kind,
        settings.gemini_model,
        session_id,
        invocation_id,
    )
    write_json_atomic(output / "agent_run_manifest.json", manifest)
    return result, manifest


def _write_result_artifacts(
    output: Path, result: WorkflowResult, service: AgentWorkflowService
) -> None:
    write_json_atomic(output / "coordinator_plan.json", result.coordinator_plan)
    write_json_atomic(output / "planner_proposals.json", result.proposals)
    write_json_atomic(output / "audit_reports.json", result.audit_reports)
    write_json_atomic(output / "layout_evaluations.json", result.layout_evaluations)
    write_json_atomic(output / "climate_analysis.json", result.climate_analysis)
    write_json_atomic(output / "coordinator_final_decision.json", result.final_decision)
    write_json_atomic(output / "final_layout.json", result.final_layout)
    write_json_atomic(output / "final_metrics.json", result.final_metrics)
    write_json_atomic(output / "reference_comparison.json", result.reference_comparison)
    for record in service.gateway.records:
        append_jsonl(output / "tool_calls.jsonl", record)


def _build_manifest(
    output: Path,
    result: WorkflowResult,
    run_id: str,
    provider: AgentProvider,
    model: str,
    session_id: str,
    invocation_id: str,
) -> AgentRunManifest:
    artifact_names = sorted(
        path.name
        for path in output.iterdir()
        if path.is_file()
        and path.name
        not in {
            "agent_run_manifest.json",
            "worker.pid",
            "heartbeat.json",
            "cancel.requested",
        }
    )
    records = tuple(
        AgentArtifactRecord(
            path=name,
            sha256=hashlib.sha256((output / name).read_bytes()).hexdigest(),
            size_bytes=(output / name).stat().st_size,
        )
        for name in artifact_names
    )
    return AgentRunManifest(
        run_id=run_id,
        mode="live" if provider is AgentProvider.LIVE_GEMINI else "demo",
        provider=provider,
        model=model,
        workflow=result.normalized_request.workflow,
        scenario_id=result.normalized_request.scenario_id,
        session_id=session_id,
        invocation_id=invocation_id,
        started_at=result.started_at,
        ended_at=result.ended_at,
        status=AgentRunState.COMPLETED,
        agent_call_count=result.agent_call_count,
        llm_call_count=result.llm_call_count,
        tool_call_count=len((output / "tool_calls.jsonl").read_text(encoding="utf-8").splitlines()),
        revision_count=result.revision_count,
        final_layout_id=result.final_decision.selected_layout_id,
        artifacts=records,
    )


def verify_agent_manifest(output: Path) -> bool:
    """Verify all checksummed relative files without trusting manifest paths."""
    manifest = AgentRunManifest.model_validate_json(
        (output / "agent_run_manifest.json").read_text(encoding="utf-8")
    )
    root = output.resolve()
    for record in manifest.artifacts:
        path = (root / record.path).resolve()
        if root not in path.parents or not path.is_file():
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256:
            return False
    return True
