"""Shared event recorder and real local MCP gateway for agent workflows."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from urban_green_digital_twin.agents.models import (
    AgentHandoffRecord,
    AgentProvider,
    AgentToolCallRecord,
)
from urban_green_digital_twin.agents.permissions import AgentRole, authorize_tool
from urban_green_digital_twin.events import (
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.mcp.domain_client import (
    McpToolTimeoutError,
    mcp_timeout_for_tool,
    run_domain_roundtrip,
)
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse


class WorkflowEventRecorder:
    """Create one canonical sequence for terminal, JSONL and later UI replay."""

    def __init__(
        self,
        run_id: str,
        output: Path,
        provider: AgentProvider,
        session_id: str,
        invocation_id: str,
        *,
        terminal: bool = True,
    ) -> None:
        self.run_id = run_id
        self.output = output
        self.provider = provider
        self.session_id = session_id
        self.invocation_id = invocation_id
        self.events: list[RunEvent] = []
        self._jsonl = JsonlEventSink(output / "event_log.jsonl")
        self._terminal = TerminalEventSink() if terminal else None

    def emit(
        self,
        event_type: EventType,
        status: EventStatus,
        summary: str,
        *,
        agent_name: str | None = None,
        workflow_phase: str,
        tool_name: str | None = None,
        tool_input_summary: dict[str, object] | None = None,
        tool_output_summary: dict[str, object] | None = None,
        duration_ms: int | None = None,
        proposal_id: str | None = None,
        revision: int | None = None,
        metadata: dict[str, object] | None = None,
        error: dict[str, object] | None = None,
    ) -> RunEvent:
        event = RunEvent.model_validate(
            {
                "run_id": self.run_id,
                "sequence_no": len(self.events),
                "agent_name": agent_name,
                "event_type": event_type,
                "status": status,
                "task_summary": summary,
                "tool_name": tool_name,
                "tool_input_summary": tool_input_summary,
                "tool_output_summary": tool_output_summary,
                "duration_ms": duration_ms,
                "provider": self.provider.value,
                "session_id": self.session_id,
                "invocation_id": self.invocation_id,
                "proposal_id": proposal_id,
                "revision": revision,
                "workflow_phase": workflow_phase,
                "metadata": metadata or {},
                "error": error,
            }
        )
        self.events.append(event)
        self._jsonl.emit(event)
        if self._terminal is not None:
            self._terminal.emit(event)
        return event

    def append_mapped(self, event: RunEvent) -> None:
        normalized = event.model_copy(update={"sequence_no": len(self.events)})
        self.events.append(normalized)
        self._jsonl.emit(normalized)
        if self._terminal is not None:
            self._terminal.emit(normalized)


class McpAgentGateway:
    """Role-authorized client that always invokes the real local STDIO server."""

    def __init__(
        self,
        recorder: WorkflowEventRecorder,
        *,
        timeout_seconds: float,
        optimizer_timeout_seconds: float,
        startup_timeout_seconds: float = 15.0,
    ) -> None:
        self.recorder = recorder
        self.timeout_seconds = timeout_seconds
        self.optimizer_timeout_seconds = optimizer_timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self.records: list[AgentToolCallRecord] = []

    def timeout_for_tool(self, tool_name: str) -> float:
        """Resolve the centrally configured hard timeout for one allowed tool."""
        return mcp_timeout_for_tool(
            tool_name,
            request_timeout_seconds=self.timeout_seconds,
            optimizer_timeout_seconds=self.optimizer_timeout_seconds,
        )

    async def call(
        self,
        role: AgentRole,
        tool_name: str,
        request: dict[str, object],
        *,
        phase: str,
    ) -> ToolResponse:
        responses = await self.call_many(role, [(tool_name, request)], phase=phase)
        return responses[0]

    async def call_many(
        self,
        role: AgentRole,
        requests: Sequence[tuple[str, dict[str, object]]],
        *,
        phase: str,
    ) -> tuple[ToolResponse, ...]:
        started_at = datetime.now(UTC)
        started = time.perf_counter()
        for name, request in requests:
            authorize_tool(role, name)
            self.recorder.emit(
                EventType.TOOL_CALL_STARTED,
                EventStatus.STARTED,
                f"{name} über lokalen MCP-STDIO-Server gestartet",
                agent_name=role.value if role is not AgentRole.TECHNICAL_WORKFLOW else "system",
                workflow_phase=phase,
                tool_name=name,
                tool_input_summary=_bounded_summary(request),
            )
        try:
            _, responses = await run_domain_roundtrip(
                requests,
                startup_timeout_seconds=self.startup_timeout_seconds,
                request_timeout_seconds=self.timeout_seconds,
                optimizer_timeout_seconds=self.optimizer_timeout_seconds,
            )
        except McpToolTimeoutError as error:
            contextual = error.with_workflow_context(
                workflow_phase=phase,
                role=role.value,
            )
            request = next(request for name, request in requests if name == contextual.tool_name)
            output_summary: dict[str, object] = {
                "error_code": "MCP_TOOL_TIMEOUT",
                "configured_timeout_seconds": contextual.configured_timeout_seconds,
            }
            record = AgentToolCallRecord(
                call_id=f"tool-{uuid4().hex[:12]}",
                run_id=self.recorder.run_id,
                agent_name=role.value,
                tool_name=contextual.tool_name,
                started_at=started_at,
                duration_ms=contextual.elapsed_seconds * 1000,
                succeeded=False,
                input_summary=_bounded_summary(request),
                output_summary=output_summary,
                error_code="MCP_TOOL_TIMEOUT",
            )
            self.records.append(record)
            self.recorder.emit(
                EventType.TOOL_CALL_FAILED,
                EventStatus.FAILED,
                "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten.",
                agent_name=(role.value if role is not AgentRole.TECHNICAL_WORKFLOW else "system"),
                workflow_phase=phase,
                tool_name=contextual.tool_name,
                tool_input_summary=record.input_summary,
                tool_output_summary=record.output_summary,
                duration_ms=round(record.duration_ms),
                error={
                    "code": "MCP_TOOL_TIMEOUT",
                    "message": (
                        "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten."
                    ),
                    "retryable": False,
                },
            )
            raise contextual from error
        elapsed = (time.perf_counter() - started) * 1000
        for (name, request), response in zip(requests, responses, strict=True):
            output = response.data or {
                "error_code": response.error.code if response.error else "TOOL_FAILED"
            }
            succeeded = response.ok
            record = AgentToolCallRecord(
                call_id=f"tool-{uuid4().hex[:12]}",
                run_id=self.recorder.run_id,
                agent_name=role.value,
                tool_name=name,
                started_at=started_at,
                duration_ms=response.duration_ms,
                succeeded=succeeded,
                input_summary=_bounded_summary(request),
                output_summary=_bounded_summary(output),
                error_code=response.error.code if response.error else None,
            )
            self.records.append(record)
            self.recorder.emit(
                EventType.TOOL_CALL_FINISHED if succeeded else EventType.TOOL_CALL_FAILED,
                EventStatus.SUCCEEDED if succeeded else EventStatus.FAILED,
                f"{name} {'erfolgreich' if succeeded else 'fehlgeschlagen'}",
                agent_name=role.value if role is not AgentRole.TECHNICAL_WORKFLOW else "system",
                workflow_phase=phase,
                tool_name=name,
                tool_input_summary=record.input_summary,
                tool_output_summary=record.output_summary,
                duration_ms=round(response.duration_ms if len(requests) > 1 else elapsed),
                error=(
                    {
                        "code": response.error.code,
                        "message": response.error.message,
                        "retryable": response.error.retryable,
                    }
                    if response.error
                    else None
                ),
            )
        return responses


def new_handoff(
    run_id: str,
    source: str,
    target: str,
    summary: str,
    *,
    proposal_id: str | None = None,
    revision: int | None = None,
) -> AgentHandoffRecord:
    return AgentHandoffRecord(
        handoff_id=f"handoff-{uuid4().hex[:12]}",
        run_id=run_id,
        source_agent=source,
        target_agent=target,
        task_summary=summary,
        proposal_id=proposal_id,
        revision=revision,
    )


def append_jsonl(path: Path, value: object) -> None:
    """Append one validated/model-dumped value without private serialization state."""
    payload = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def _bounded_summary(value: object) -> dict[str, object]:
    """Bound nested tool payloads while retaining audit-relevant small fields."""
    if not isinstance(value, dict):
        return {"value_type": type(value).__name__}
    result: dict[str, object] = {}
    for key, item in value.items():
        if key.casefold() in {"google_api_key", "api_key", "token", "authorization"}:
            result[key] = "[REDACTED]"
        elif isinstance(item, list) and len(item) > 20:
            result[key] = {"count": len(item)}
        elif isinstance(item, dict) and len(item) > 30:
            result[key] = {"field_count": len(item)}
        else:
            result[key] = item
    return result
