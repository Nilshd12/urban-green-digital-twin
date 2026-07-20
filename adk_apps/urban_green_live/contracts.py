"""Static, secret-free contracts for the development-only ADK Web adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from urban_green_digital_twin.agents.models import (
    AuditorAssessmentOutput,
    ClimateAssessmentOutput,
    CoordinatorFinalDecision,
    CoordinatorPlanOutput,
    NormalizedPlanningRequest,
    PlannerProposalOutput,
    PlannerRevisionOutput,
    WorkflowVariant,
)
from urban_green_digital_twin.agents.permissions import AgentRole, tools_for_role

PRESENTATION_PROMPT = (
    "Run the guided urban green planning workflow for scenario "
    "demo-city-square with 6 trees and a budget of 30000."
)
ADK_WEB_DEFAULT_MAX_LLM_CALLS = 12
ADK_WEB_MIN_LLM_CALLS = 1
ADK_WEB_MAX_LLM_CALLS = 20
ADK_WEB_DEFAULT_MIN_LLM_INTERVAL_SECONDS = 15.0
ADK_WEB_MIN_LLM_INTERVAL_SECONDS = 0.0
ADK_WEB_MAX_LLM_INTERVAL_SECONDS = 120.0
WEB_MAX_REVISIONS = 2


class AdkWebSettings(BaseSettings):
    """Development-only settings with process environment precedence."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    max_llm_calls: int = Field(
        default=ADK_WEB_DEFAULT_MAX_LLM_CALLS,
        ge=ADK_WEB_MIN_LLM_CALLS,
        le=ADK_WEB_MAX_LLM_CALLS,
        validation_alias="ADK_WEB_MAX_LLM_CALLS",
    )
    min_llm_interval_seconds: float = Field(
        default=ADK_WEB_DEFAULT_MIN_LLM_INTERVAL_SECONDS,
        ge=ADK_WEB_MIN_LLM_INTERVAL_SECONDS,
        le=ADK_WEB_MAX_LLM_INTERVAL_SECONDS,
        validation_alias="ADK_WEB_MIN_LLM_INTERVAL_SECONDS",
    )


class AdkWebLlmLimitDiagnostic(BaseModel):
    """Safe bounded artifact for an exhausted development LLM budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    error_code: Literal["LLM_CALL_LIMIT"] = "LLM_CALL_LIMIT"
    configured_limit: int = Field(ge=ADK_WEB_MIN_LLM_CALLS, le=ADK_WEB_MAX_LLM_CALLS)
    consumed_calls: int = Field(ge=0)
    role: str = Field(min_length=1, max_length=100)
    workflow_phase: str = Field(min_length=1, max_length=100)


class AdkWebModelRateLimitDiagnostic(BaseModel):
    """Safe bounded artifact for an external model rate-limit response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    error_code: Literal["MODEL_RATE_LIMIT"] = "MODEL_RATE_LIMIT"
    model: str = Field(min_length=1, max_length=200)
    role: str = Field(min_length=1, max_length=100)
    workflow_phase: str = Field(min_length=1, max_length=100)
    configured_min_interval_seconds: float = Field(
        ge=ADK_WEB_MIN_LLM_INTERVAL_SECONDS,
        le=ADK_WEB_MAX_LLM_INTERVAL_SECONDS,
    )
    consumed_llm_calls: int = Field(ge=0)
    retry_after_seconds: float | None = Field(default=None, ge=0, le=86_400)


def load_adk_web_settings(
    *,
    env_file: str | Path | None = ".env",
) -> AdkWebSettings:
    """Load and clearly classify invalid development-only configuration."""
    try:
        return AdkWebSettings(_env_file=env_file)
    except ValidationError as error:
        invalid_fields = {
            str(item) for detail in error.errors(include_url=False) for item in detail["loc"]
        }
        if invalid_fields & {
            "ADK_WEB_MIN_LLM_INTERVAL_SECONDS",
            "min_llm_interval_seconds",
        }:
            raise RuntimeError(
                "ADK_WEB_CONFIGURATION_INVALID: "
                "ADK_WEB_MIN_LLM_INTERVAL_SECONDS must be a number from "
                f"{ADK_WEB_MIN_LLM_INTERVAL_SECONDS:g} to "
                f"{ADK_WEB_MAX_LLM_INTERVAL_SECONDS:g}"
            ) from error
        raise RuntimeError(
            "ADK_WEB_CONFIGURATION_INVALID: ADK_WEB_MAX_LLM_CALLS must be "
            f"an integer from {ADK_WEB_MIN_LLM_CALLS} to {ADK_WEB_MAX_LLM_CALLS}"
        ) from error


@dataclass(frozen=True)
class TraceStep:
    """One visible role step and its real ADK transport contract."""

    agent_name: str
    role: AgentRole
    output_schema: type[BaseModel]
    description: str
    tool_names: tuple[str, ...]
    transport: Literal["set_model_response", "deterministic"]


TRACE_STEPS = (
    TraceStep(
        agent_name="coordinator_plan",
        role=AgentRole.COORDINATOR,
        output_schema=CoordinatorPlanOutput,
        description="Coordinator normalizes the guided request and fixes the workflow.",
        tool_names=tools_for_role(AgentRole.COORDINATOR),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="urban_planner_initial",
        role=AgentRole.URBAN_PLANNER,
        output_schema=PlannerProposalOutput,
        description="Urban Planner creates the intentionally auditable first proposal.",
        tool_names=tools_for_role(AgentRole.URBAN_PLANNER),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="auditor_initial",
        role=AgentRole.AUDITOR,
        output_schema=AuditorAssessmentOutput,
        description="Auditor checks the first proposal against deterministic constraints.",
        tool_names=tools_for_role(AgentRole.AUDITOR),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="urban_planner_revision",
        role=AgentRole.URBAN_PLANNER,
        output_schema=PlannerRevisionOutput,
        description="Urban Planner replaces only positions rejected by the Auditor.",
        tool_names=tools_for_role(AgentRole.URBAN_PLANNER),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="auditor_approval",
        role=AgentRole.AUDITOR,
        output_schema=AuditorAssessmentOutput,
        description="Auditor validates the corrected proposal independently.",
        tool_names=tools_for_role(AgentRole.AUDITOR),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="climate_analyst",
        role=AgentRole.CLIMATE_ANALYST,
        output_schema=ClimateAssessmentOutput,
        description="Climate Analyst narrates application-owned simulation comparisons.",
        tool_names=tools_for_role(AgentRole.CLIMATE_ANALYST),
        transport="set_model_response",
    ),
    TraceStep(
        agent_name="coordinator_final",
        role=AgentRole.COORDINATOR,
        output_schema=CoordinatorFinalDecision,
        description="Coordinator deterministically finalizes the audited recommendation.",
        tool_names=(),
        transport="deterministic",
    ),
)

TRACE_ROLES = frozenset(step.role for step in TRACE_STEPS)
_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


def normalized_request_from_web_message(message: str) -> NormalizedPlanningRequest:
    """Accept the documented presentation request and apply CLI-equivalent defaults."""
    normalized = " ".join(message.split())
    if normalized.casefold() != PRESENTATION_PROMPT.casefold():
        raise ValueError(
            "ADK_WEB_REQUEST_INVALID: use the documented guided presentation prompt exactly"
        )
    return NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request=message,
        tree_count=6,
        budget_units=30_000,
        workflow=WorkflowVariant.GUIDED,
        max_revisions=WEB_MAX_REVISIONS,
    )


def invocation_output_directory(
    project_root: Path,
    *,
    session_id: str,
    invocation_id: str,
) -> Path:
    """Return one confined, non-overwriting directory per ADK invocation."""

    def safe_segment(value: str) -> str:
        sanitized = _SAFE_SEGMENT.sub("_", value).strip("._")
        if not sanitized:
            raise ValueError("ADK_WEB_PATH_INVALID: empty session or invocation identifier")
        return sanitized[:120]

    run_root = (project_root / "runs" / "adk-web").resolve()
    candidate = (run_root / safe_segment(session_id) / safe_segment(invocation_id)).resolve()
    if run_root not in candidate.parents:
        raise ValueError("ADK_WEB_PATH_INVALID: output escaped the ADK Web run directory")
    return candidate
