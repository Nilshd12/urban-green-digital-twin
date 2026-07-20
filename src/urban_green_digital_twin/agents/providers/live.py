"""Bounded Google ADK Runner adapter for real Gemini role decisions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.events import Event as AdkEvent
from google.adk.models import LlmRequest
from google.adk.runners import RunConfig, Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import BaseModel, ValidationError

from urban_green_digital_twin.agents.factory import create_live_llm_agent
from urban_green_digital_twin.agents.models import (
    CoordinatorFinalDecision,
    InvalidAgentOutputDiagnostic,
    OutputSerializationDiagnostic,
)
from urban_green_digital_twin.agents.permissions import AgentRole, create_adk_mcp_toolset
from urban_green_digital_twin.agents.structured_output import (
    InvalidAgentOutputError,
    OutputSerializationError,
    build_output_diagnostic,
    classify_output_serialization_error,
    validate_structured_output,
)
from urban_green_digital_twin.config import Settings

T = TypeVar("T", bound=BaseModel)
AdkEventCallback = Callable[[AdkEvent], Awaitable[None] | None]


class LiveDecisionProvider:
    """Execute schema-constrained LlmAgents with explicit limits and no fallback."""

    provider_name = "live_gemini"

    def __init__(
        self,
        settings: Settings,
        *,
        project_root: Path,
        event_callback: AdkEventCallback | None = None,
    ) -> None:
        if settings.app_mode.value != "live":
            raise ValueError("LIVE_CONFIGURATION: LiveDecisionProvider requires APP_MODE=live")
        if not settings.gemini_model.startswith("gemini-"):
            raise ValueError("INVALID_MODEL: GEMINI_MODEL must name a Gemini model")
        self.settings = settings
        self.project_root = project_root
        self.event_callback = event_callback
        self.llm_call_count = 0
        self.last_diagnostic: InvalidAgentOutputDiagnostic | None = None
        self.last_serialization_diagnostic: OutputSerializationDiagnostic | None = None
        self._session_service = InMemorySessionService()
        self._current_role: AgentRole | None = None
        self._current_schema: type[BaseModel] | None = None
        self._validation_attempts = 0

    async def decide(
        self,
        role: AgentRole,
        schema: type[T],
        prompt: str,
        *,
        session_id: str,
        invocation_id: str,
        allow_domain_tools: bool = True,
    ) -> T:
        """Run one real LlmAgent and validate its final structured output."""
        if self.llm_call_count >= self.settings.agent_max_llm_calls:
            raise RuntimeError("LLM_CALL_LIMIT: maximum LLM calls reached")
        self.last_diagnostic = None
        self.last_serialization_diagnostic = None
        self._current_role = role
        self._current_schema = schema
        self._validation_attempts = 0
        toolset = (
            create_adk_mcp_toolset(
                role,
                timeout_seconds=self.settings.mcp_request_timeout_seconds,
                project_root=self.project_root,
            )
            if allow_domain_tools
            else None
        )
        agent: LlmAgent = create_live_llm_agent(
            role, output_schema=schema, toolset=toolset, settings=self.settings
        )
        agent.before_model_callback = self._count_llm_call
        agent.on_tool_error_callback = self._handle_output_schema_tool_error
        runner = Runner(
            agent=agent,
            app_name="agents",
            session_service=self._session_service,
        )
        try:
            current_prompt = prompt
            for repair in (False, True):
                try:
                    value = await self._run_once(
                        runner,
                        role,
                        schema,
                        current_prompt,
                        session_id=session_id,
                        invocation_id=invocation_id,
                        repair=repair,
                    )
                    validated = validate_structured_output(schema, value)
                    self.last_diagnostic = None
                    return validated
                except (ValueError, ValidationError) as error:
                    expected_attempt = 2 if repair else 1
                    if (
                        self._validation_attempts >= expected_attempt
                        and self.last_diagnostic is not None
                    ):
                        diagnostic = self.last_diagnostic
                    else:
                        diagnostic = self._record_validation_failure(role, schema, value, error)
                    if repair:
                        raise InvalidAgentOutputError(diagnostic) from error
                    current_prompt = self._repair_prompt(prompt, diagnostic)
        except TypeError as error:
            diagnostic = classify_output_serialization_error(
                role=role,
                schema=schema,
                error=error,
            )
            if diagnostic is None:
                raise
            self.last_serialization_diagnostic = diagnostic
            raise OutputSerializationError(diagnostic) from error
        except TimeoutError as error:
            raise RuntimeError("LLM_TIMEOUT: Gemini call exceeded 60 seconds") from error
        finally:
            if toolset is not None:
                await toolset.close()
        raise RuntimeError("INVALID_AGENT_OUTPUT: unreachable validation state")

    async def trace_deterministic_final(
        self,
        decision: CoordinatorFinalDecision,
        *,
        session_id: str,
        invocation_id: str,
    ) -> None:
        """Allow adapters to expose the application-owned final step without an LLM."""
        del decision, session_id, invocation_id

    async def _run_once(
        self,
        runner: Runner,
        role: AgentRole,
        schema: type[BaseModel],
        prompt: str,
        *,
        session_id: str,
        invocation_id: str,
        repair: bool,
    ) -> object:
        if self.llm_call_count >= self.settings.agent_max_llm_calls:
            raise RuntimeError("LLM_CALL_LIMIT: maximum LLM calls reached")
        remaining_llm_calls = self.settings.agent_max_llm_calls - self.llm_call_count
        local_limit = 1 if repair else remaining_llm_calls
        suffix = "repair" if repair else "initial"
        call_session_id = f"{session_id}-{role.value}-{self.llm_call_count + 1}-{suffix}"
        await self._session_service.create_session(
            app_name="agents",
            user_id="local-user",
            session_id=call_session_id,
        )
        final_output: object | None = None
        final_text: str | None = None
        async with asyncio.timeout(self.settings.agent_llm_timeout_seconds):
            async for event in runner.run_async(
                user_id="local-user",
                session_id=call_session_id,
                invocation_id=invocation_id,
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                f"Return exactly one JSON object matching {schema.__name__}. "
                                "Use exact field names and enum values. Do not use Markdown, "
                                "an introduction, trailing explanation, or extra fields. "
                                "Call a domain tool only when required evidence is missing.\n\n"
                                + prompt
                            )
                        )
                    ],
                ),
                run_config=RunConfig(max_llm_calls=local_limit),
            ):
                if self.event_callback is not None:
                    result = self.event_callback(event)
                    if asyncio.iscoroutine(result):
                        await result
                if (
                    event.output is not None
                    and event.content is not None
                    and event.content.role == "model"
                    and not event.get_function_calls()
                    and not event.get_function_responses()
                ):
                    final_output = event.output
                if event.content and event.content.parts:
                    texts = [
                        part.text for part in event.content.parts if part.text and not part.thought
                    ]
                    if texts:
                        final_text = "\n".join(texts)
        if final_output is not None:
            return final_output
        if final_text is not None:
            return final_text
        raise ValueError("no structured output returned")

    def _count_llm_call(
        self,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> None:
        """Count and bound actual model steps across all role-specific runners."""
        del callback_context, llm_request
        if self.llm_call_count >= self.settings.agent_max_llm_calls:
            raise RuntimeError("LLM_CALL_LIMIT: maximum LLM calls reached")
        self.llm_call_count += 1

    def _handle_output_schema_tool_error(
        self,
        tool: BaseTool,
        args: dict[str, object],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, object] | None:
        del tool_context
        if (
            tool.name != "set_model_response"
            or not isinstance(error, ValidationError)
            or self._current_role is None
            or self._current_schema is None
        ):
            return None
        diagnostic = self._record_validation_failure(
            self._current_role,
            self._current_schema,
            args,
            error,
        )
        if diagnostic.validation_attempts >= 2:
            raise InvalidAgentOutputError(diagnostic) from error
        return {
            "error": "Structured output did not match the required schema.",
            "error_types": list(diagnostic.error_types),
            "field_paths": list(diagnostic.field_paths),
            "repair_attempts_remaining": 1,
        }

    def _record_validation_failure(
        self,
        role: AgentRole,
        schema: type[BaseModel],
        value: object,
        error: Exception,
    ) -> InvalidAgentOutputDiagnostic:
        self._validation_attempts += 1
        diagnostic = build_output_diagnostic(
            role=role,
            model_name=self.settings.gemini_model,
            schema=schema,
            value=value,
            error=error,
            validation_attempts=min(self._validation_attempts, 2),
            secrets=self.settings.configured_secret_values(),
            native_output_schema=True,
            previous=self.last_diagnostic,
        )
        self.last_diagnostic = diagnostic
        return diagnostic

    @staticmethod
    def _repair_prompt(
        original_prompt: str,
        diagnostic: InvalidAgentOutputDiagnostic,
    ) -> str:
        coordinator_action_path = "$.next_requested_action"
        if (
            diagnostic.expected_schema in {"CoordinatorPlan", "CoordinatorPlanOutput"}
            and "literal_error" in diagnostic.error_types
            and coordinator_action_path in diagnostic.field_paths
        ):
            invalid_value = diagnostic.invalid_value_summaries.get(
                coordinator_action_path, "[value unavailable]"
            )
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools.\n\n"
                "Field:\n"
                "$.next_requested_action\n\n"
                "Invalid value:\n"
                f"{json.dumps(invalid_value, ensure_ascii=False)}\n\n"
                "Required exact value:\n"
                '"load_baseline_and_plan"\n\n'
                f"Return the complete corrected {diagnostic.expected_schema} JSON object. "
                "Do not return explanations, Markdown or tool names."
            )
        elif diagnostic.expected_schema == "PlannerProposalOutput":
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                "Return the complete PlannerProposalOutput JSON object through "
                "set_model_response. Include every required PlannerProposalOutput field and "
                "use exact field names and enum values. Do not add workflow actions, request "
                "fields, identifiers, costs or derived fields. Do not return an explanation, "
                "Markdown, German or English prose or a summary outside the JSON object, or a "
                "statement that no further steps are required. The Auditor decides whether "
                "the proposal can proceed. A partial object is invalid."
            )
        elif diagnostic.expected_schema == "PlannerRevisionOutput":
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                "Return the complete PlannerRevisionOutput JSON object through "
                "set_model_response. Include correction_request_id, the complete replacements "
                "list, evidence_summary and assumptions. Each replacement must include the "
                "Auditor-provided rejected_tree_id, position, species and evidence_summary. "
                "Do not return accepted trees or add workflow actions, request fields, "
                "proposal IDs, candidate IDs, costs or derived fields. Do not return an "
                "explanation, Markdown or prose outside the JSON object. A lone corrected "
                "field or replacement is invalid unless it is the complete required object."
            )
        elif diagnostic.expected_schema == "AuditorAssessmentOutput":
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                "Return the complete AuditorAssessmentOutput JSON object through "
                "set_model_response with only assessment_summary, evidence_summary and "
                "assumptions. Do not return proposal IDs, approval flags, tool references, "
                "positions, violation codes, rejected tree IDs, correction requests or "
                "workflow actions. Do not use placeholders such as 'none', 'null' or 'n/a'. "
                "Do not return explanations, Markdown or prose outside the JSON object."
            )
        elif diagnostic.expected_schema == "ClimateAssessmentOutput":
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                "Return the complete ClimateAssessmentOutput JSON object through "
                "set_model_response with only assessment_summary, the complete trade_offs "
                "list, recommendation, evidence_summary and assumptions. Return narrative "
                "interpretation only. Do not return or recalculate measurements, scores, "
                "differences, numbers, units, identifiers or tool references. Do not return "
                "explanations, Markdown or prose outside the JSON object."
            )
        elif diagnostic.expected_schema == "CoordinatorFinalAssessmentOutput":
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                "Return the complete CoordinatorFinalAssessmentOutput JSON object through "
                "set_model_response with only decision_summary, accepted_trade_offs, "
                "unresolved_limitations and recommendation_summary. Return narrative text "
                "only. Do not return layout IDs, approval flags, measurements, scores, "
                "units, tool references or workflow actions. Do not return explanations, "
                "Markdown or prose outside the JSON object."
            )
        else:
            correction = (
                "This is the single allowed repair attempt. Do not call domain tools. "
                f"Correct schema errors {list(diagnostic.error_types)} at "
                f"{list(diagnostic.field_paths)}. Return the complete corrected "
                f"{diagnostic.expected_schema} JSON object. Do not return explanations "
                "or Markdown."
            )
        return (
            correction
            + "\n\nOriginal task (return its complete corrected output object):\n"
            + original_prompt
        )
