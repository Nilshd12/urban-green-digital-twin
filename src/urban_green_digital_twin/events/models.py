"""Canonical Pydantic models for observable run events."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

AgentName = Literal[
    "coordinator",
    "urban_planner",
    "climate_analyst",
    "auditor",
    "simulation_engine",
    "deterministic_optimizer",
    "system",
]


class EventType(StrEnum):
    """Event types defined by the architecture specification."""

    RUN_STATE_CHANGED = "run_state_changed"
    AGENT_STATUS_CHANGED = "agent_status_changed"
    TASK_DELEGATED = "task_delegated"
    HANDOFF_CREATED = "handoff_created"
    DECISION_RECORDED = "decision_recorded"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_CALL_FINISHED = "tool_call_finished"
    AUDIT_WARNING = "audit_warning"
    LAYOUT_REJECTED = "layout_rejected"
    LAYOUT_ACCEPTED = "layout_accepted"
    SIMULATION_PROGRESS = "simulation_progress"
    ARTIFACT_CREATED = "artifact_created"
    MODE_SELECTED = "mode_selected"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"
    RUN_CANCELLED = "run_cancelled"
    OPTIMIZATION_STARTED = "optimization_started"
    BASELINE_EVALUATED = "baseline_evaluated"
    HEAT_ISLANDS_DETECTED = "heat_islands_detected"
    CANDIDATES_GENERATED = "candidates_generated"
    CANDIDATE_REJECTED = "candidate_rejected"
    CANDIDATE_EVALUATED = "candidate_evaluated"
    TREE_SELECTED = "tree_selected"
    GREEDY_ROUND_COMPLETED = "greedy_round_completed"
    LOCAL_SEARCH_STARTED = "local_search_started"
    LAYOUT_SWAP_TESTED = "layout_swap_tested"
    LAYOUT_IMPROVED = "layout_improved"
    OPTIMIZATION_COMPLETED = "optimization_completed"
    OPTIMIZATION_FAILED = "optimization_failed"
    ARTIFACTS_WRITTEN = "artifacts_written"
    WORKFLOW_STARTED = "workflow_started"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    AGENT_RESPONSE_RECEIVED = "agent_response_received"
    TOOL_CALL_FAILED = "tool_call_failed"
    STRUCTURED_OUTPUT_VALIDATED = "structured_output_validated"
    STRUCTURED_OUTPUT_REJECTED = "structured_output_rejected"
    CORRECTION_ROUND_STARTED = "correction_round_started"
    FINAL_DECISION_CREATED = "final_decision_created"


class EventStatus(StrEnum):
    """Lifecycle status attached to a run event."""

    STARTED = "started"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    WARNING = "warning"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventError(BaseModel):
    """Safe, structured error information without stack traces."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=1000)
    retryable: bool = False


class RunEvent(BaseModel):
    """Single source event sent unchanged by identity to every configured sink."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    event_id: UUID = Field(default_factory=uuid4)
    sequence_no: int = Field(default=0, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str = Field(min_length=1, max_length=200)
    agent_name: AgentName | None = None
    event_type: EventType
    status: EventStatus
    task_summary: str | None = Field(default=None, max_length=1000)
    decision_summary: str | None = Field(default=None, max_length=1000)
    tool_name: str | None = Field(default=None, min_length=1, max_length=200)
    tool_input_summary: dict[str, JsonValue] | None = None
    tool_output_summary: dict[str, JsonValue] | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    parent_event_id: UUID | None = None
    error: EventError | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    provider: Literal["live_gemini", "scripted_demo"] | None = None
    session_id: str | None = Field(default=None, max_length=200)
    invocation_id: str | None = Field(default=None, max_length=200)
    proposal_id: str | None = Field(default=None, max_length=200)
    revision: int | None = Field(default=None, ge=0, le=2)
    workflow_phase: str | None = Field(default=None, max_length=100)
    adk_event_id: str | None = Field(default=None, max_length=200)
    function_call_id: str | None = Field(default=None, max_length=200)

    @field_validator("timestamp")
    @classmethod
    def require_aware_timestamp(cls, value: datetime) -> datetime:
        """Require timezone-aware timestamps and normalize them to UTC."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_relations(self) -> Self:
        """Reject self-parenting and require error details for failed events."""
        if self.parent_event_id == self.event_id:
            raise ValueError("parent_event_id must differ from event_id")
        if self.status is EventStatus.FAILED and self.error is None:
            raise ValueError("failed events require structured error details")
        return self
