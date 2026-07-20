"""Development-only common-invocation workflow used by Google ADK Web."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.events import Event as AdkEvent
from google.adk.models import LlmRequest
from google.adk.models.google_llm import Gemini
from google.adk.runners import RunConfig
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

from urban_green_digital_twin.agents.factory import load_role_prompt
from urban_green_digital_twin.agents.metric_payloads import find_tool_result_schema_error
from urban_green_digital_twin.agents.models import (
    AgentProvider,
    AnalystMetricMismatchDiagnostic,
    CoordinatorFinalDecision,
    InvalidAgentOutputDiagnostic,
    McpToolTimeoutDiagnostic,
    ToolResultSchemaDiagnostic,
)
from urban_green_digital_twin.agents.permissions import (
    AgentRole,
    create_adk_mcp_toolset,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.runtime import (
    McpAgentGateway,
    WorkflowEventRecorder,
    append_jsonl,
)
from urban_green_digital_twin.agents.session import write_json_atomic
from urban_green_digital_twin.agents.structured_output import (
    InvalidAgentOutputError,
    OutputSerializationError,
    build_output_diagnostic,
    classify_output_serialization_error,
    validate_structured_output,
)
from urban_green_digital_twin.agents.workflow import (
    AgentWorkflowService,
    WorkflowResult,
    find_analyst_metric_mismatch,
)
from urban_green_digital_twin.config import AppMode, Settings, load_settings
from urban_green_digital_twin.mcp.domain_client import find_mcp_tool_timeout
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse

from .contracts import (
    TRACE_STEPS,
    AdkWebLlmLimitDiagnostic,
    AdkWebModelRateLimitDiagnostic,
    AdkWebSettings,
    invocation_output_directory,
    load_adk_web_settings,
    normalized_request_from_web_message,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL = str(Settings.model_fields["gemini_model"].default)
_MODEL_NAME = os.environ.get("GEMINI_MODEL", _DEFAULT_MODEL).strip()
if not _MODEL_NAME.startswith("gemini-"):
    raise ValueError("INVALID_MODEL: GEMINI_MODEL must name a Gemini model")

_RETRY_DELAY_PATTERN = re.compile(r"\A(?P<seconds>\d+(?:\.\d+)?)(?:s)?\Z")


class AdkWebModelRateLimiter:
    """Serialize real model request starts for one ADK Web invocation."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if not 0 <= min_interval_seconds <= 120:
            raise ValueError("minimum LLM interval must be from 0 to 120 seconds")
        self.min_interval_seconds = min_interval_seconds
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self._lock = asyncio.Lock()
        self._last_started_at: float | None = None

    async def wait_before_model(self, agent_name: str) -> None:
        """Wait locally until this invocation may start its next model request."""
        async with self._lock:
            now = self._clock()
            wait_seconds = (
                0.0
                if self._last_started_at is None
                else max(
                    0.0,
                    self.min_interval_seconds - (now - self._last_started_at),
                )
            )
            if wait_seconds > 0:
                print(
                    f"Rate limiter: waiting {wait_seconds:.1f} seconds before {agent_name}",
                    flush=True,
                )
                await self._sleep(wait_seconds)
                now = self._clock()
            self._last_started_at = now


class _InvocationRateLimiterRegistry:
    """Route every ADK node callback to its invocation-owned shared limiter."""

    def __init__(self) -> None:
        self._limiters: dict[str, AdkWebModelRateLimiter] = {}

    def register(self, invocation_id: str, limiter: AdkWebModelRateLimiter) -> None:
        if invocation_id in self._limiters:
            raise RuntimeError("ADK_WEB_RATE_LIMITER_CONFLICT: invocation already registered")
        self._limiters[invocation_id] = limiter

    def unregister(self, invocation_id: str) -> None:
        self._limiters.pop(invocation_id, None)

    async def before_model_callback(
        self,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> None:
        """Apply the invocation limiter immediately before the ADK model transport."""
        del llm_request
        limiter = self._limiters.get(callback_context.invocation_id)
        if limiter is None:
            raise RuntimeError("ADK_WEB_RATE_LIMITER_CONTEXT_MISSING: invocation is not registered")
        await limiter.wait_before_model(callback_context.agent_name)


_INVOCATION_RATE_LIMITERS = _InvocationRateLimiterRegistry()


@dataclass
class _QueuedTraceEvent:
    event: AdkEvent
    processed: asyncio.Event


@dataclass
class _RunOutputSelector:
    """Select one agent run's validated structured result before text fallbacks."""

    agent_name: str
    schema: type[BaseModel]
    pending_set_response_calls: dict[str, str] = field(default_factory=dict)
    structured_output: BaseModel | None = None
    final_output: object | None = None
    final_text: str | None = None

    def observe(self, event: AdkEvent) -> None:
        if event.author != self.agent_name:
            return
        for call in event.get_function_calls():
            if call.name == "set_model_response" and call.id:
                self.pending_set_response_calls[call.id] = call.name
        for response in event.get_function_responses():
            if (
                not response.id
                or response.name != "set_model_response"
                or self.pending_set_response_calls.pop(response.id, None) != "set_model_response"
            ):
                continue
            try:
                validated = validate_structured_output(self.schema, response.response)
            except (ValueError, ValidationError):
                continue
            self.structured_output = validated
        if not event.is_final_response():
            return
        if event.output is not None:
            self.final_output = event.output
        if event.content and event.content.parts:
            texts = [part.text for part in event.content.parts if part.text and not part.thought]
            if texts:
                self.final_text = "\n".join(texts)

    def result(self) -> object:
        if self.structured_output is not None:
            return self.structured_output
        if self.final_output is not None:
            return self.final_output
        if self.final_text is not None:
            return self.final_text
        raise ValueError("no structured output returned")


class _TraceBridge:
    """Synchronize background application work with the outer ADK Runner."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[_QueuedTraceEvent | None] = asyncio.Queue()

    async def publish(self, event: AdkEvent) -> None:
        processed = asyncio.Event()
        await self.queue.put(_QueuedTraceEvent(event=event, processed=processed))
        await processed.wait()

    async def close(self) -> None:
        await self.queue.put(None)


def _without_thought_parts(event: AdkEvent) -> AdkEvent:
    """Remove hidden thought parts while retaining normal structured communication."""
    if event.content is None or not event.content.parts:
        return event
    safe_parts = [part for part in event.content.parts if not part.thought]
    if len(safe_parts) == len(event.content.parts):
        return event
    safe_content = event.content.model_copy(update={"parts": safe_parts})
    return event.model_copy(update={"content": safe_content})


class TraceMcpAgentGateway(McpAgentGateway):
    """Run the real gateway and expose its actual calls in the common ADK trace."""

    def __init__(
        self,
        recorder: WorkflowEventRecorder,
        *,
        timeout_seconds: float,
        optimizer_timeout_seconds: float,
        startup_timeout_seconds: float,
        invocation_id: str,
        bridge: _TraceBridge,
    ) -> None:
        super().__init__(
            recorder,
            timeout_seconds=timeout_seconds,
            optimizer_timeout_seconds=optimizer_timeout_seconds,
            startup_timeout_seconds=startup_timeout_seconds,
        )
        self._invocation_id = invocation_id
        self._bridge = bridge

    async def call_many(
        self,
        role: AgentRole,
        requests: Sequence[tuple[str, dict[str, object]]],
        *,
        phase: str,
    ) -> tuple[ToolResponse, ...]:
        call_ids = [f"adk-web-tool-{uuid4().hex[:12]}" for _ in requests]
        for call_id, (tool_name, request) in zip(call_ids, requests, strict=True):
            args = to_jsonable_python(request)
            if not isinstance(args, dict):
                raise TypeError("ADK Web tool arguments must be a JSON object")
            await self._bridge.publish(
                AdkEvent(
                    invocation_id=self._invocation_id,
                    author=role.value,
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id=call_id,
                                    name=tool_name,
                                    args=args,
                                )
                            )
                        ],
                    ),
                )
            )
        try:
            responses = await super().call_many(role, requests, phase=phase)
        except Exception as error:
            error_code = (
                "MCP_TOOL_TIMEOUT"
                if find_mcp_tool_timeout(error) is not None
                else "MCP_TOOL_EXECUTION_FAILED"
            )
            for call_id, (tool_name, _) in zip(call_ids, requests, strict=True):
                await self._publish_tool_response(
                    call_id,
                    tool_name,
                    {"ok": False, "error_code": error_code},
                )
            raise
        for call_id, (tool_name, _), response in zip(call_ids, requests, responses, strict=True):
            await self._publish_tool_response(
                call_id,
                tool_name,
                response.model_dump(mode="json"),
            )
        return responses

    async def _publish_tool_response(
        self,
        call_id: str,
        tool_name: str,
        response: dict[str, object],
    ) -> None:
        await self._bridge.publish(
            AdkEvent(
                invocation_id=self._invocation_id,
                author="technical_workflow",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call_id,
                                name=tool_name,
                                response=response,
                            )
                        )
                    ],
                ),
            )
        )


class DeterministicCoordinatorFinalAgent(BaseAgent):
    """Visible final Coordinator node that only validates application-owned evidence."""

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[AdkEvent, None]:
        decision = CoordinatorFinalDecision.model_validate_json(_message_text(ctx.user_content))
        yield AdkEvent(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "Final decision deterministically assembled from audited "
                            "application evidence."
                        )
                    )
                ],
            ),
            output=decision.model_dump(mode="json"),
        )


class AdkWebDecisionProvider(LiveDecisionProvider):
    """Use registered role agents directly in the outer ADK Web invocation."""

    def __init__(
        self,
        settings: Settings,
        *,
        project_root: Path,
        invocation_context: InvocationContext,
        agents: dict[str, LlmAgent],
        final_agent: DeterministicCoordinatorFinalAgent,
        bridge: _TraceBridge,
        model_name: str,
    ) -> None:
        self.settings = settings
        self.project_root = project_root
        self.event_callback = None
        self.llm_call_count = 0
        self.last_diagnostic = None
        self.last_serialization_diagnostic = None
        self._current_role: AgentRole | None = None
        self._current_schema: type[BaseModel] | None = None
        self._validation_attempts = 0
        self._invocation_context = invocation_context
        self._agents = agents
        self._final_agent = final_agent
        self._bridge = bridge
        self.model_name = model_name
        self._step_offsets: defaultdict[tuple[AgentRole, str], int] = defaultdict(int)
        self._current_agent_name: str | None = None

    async def decide[T: BaseModel](
        self,
        role: AgentRole,
        schema: type[T],
        prompt: str,
        *,
        session_id: str,
        invocation_id: str,
        allow_domain_tools: bool = True,
    ) -> T:
        del session_id
        if invocation_id != self._invocation_context.invocation_id:
            raise RuntimeError("ADK_WEB_CONTEXT_MISMATCH: invocation id changed")
        self.last_diagnostic = None
        self.last_serialization_diagnostic = None
        self._current_role = role
        self._current_schema = schema
        self._validation_attempts = 0
        agent = self._next_agent(role, schema)
        if allow_domain_tools != bool(agent.tools):
            raise RuntimeError("ADK_WEB_TOOL_POLICY_MISMATCH: call-specific tool policy changed")
        current_prompt = prompt
        try:
            for repair in (False, True):
                value: object = {}
                try:
                    value = await self._run_agent(agent, schema, current_prompt)
                    validated = validate_structured_output(schema, value)
                    self.last_diagnostic = None
                    return validated
                except (ValueError, ValidationError) as error:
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
        raise RuntimeError("INVALID_AGENT_OUTPUT: unreachable ADK Web validation state")

    async def trace_deterministic_final(
        self,
        decision: CoordinatorFinalDecision,
        *,
        session_id: str,
        invocation_id: str,
    ) -> None:
        """Execute and publish the visible final BaseAgent without model usage."""
        del session_id
        if invocation_id != self._invocation_context.invocation_id:
            raise RuntimeError("ADK_WEB_CONTEXT_MISMATCH: invocation id changed")
        self._current_role = AgentRole.COORDINATOR
        self._current_schema = CoordinatorFinalDecision
        self._current_agent_name = self._final_agent.name
        parent_context = self._invocation_context.model_copy(
            update={
                "user_content": types.Content(
                    role="user",
                    parts=[types.Part(text=decision.model_dump_json())],
                )
            }
        )
        observed: CoordinatorFinalDecision | None = None
        async for event in self._final_agent.run_async(parent_context):
            safe_event = _without_thought_parts(event)
            if safe_event.usage_metadata is not None:
                raise RuntimeError(
                    "DETERMINISTIC_FINAL_LLM_CALL: coordinator_final emitted model usage"
                )
            if safe_event.output is not None:
                observed = CoordinatorFinalDecision.model_validate(safe_event.output)
            await self._bridge.publish(safe_event)
        if observed != decision:
            raise RuntimeError(
                "DETERMINISTIC_FINAL_OUTPUT_MISMATCH: coordinator_final changed the decision"
            )

    def _next_agent[T: BaseModel](
        self,
        role: AgentRole,
        schema: type[T],
    ) -> LlmAgent:
        key = (role, schema.__name__)
        matching = [
            step
            for step in TRACE_STEPS
            if step.transport == "set_model_response"
            and step.role is role
            and step.output_schema is schema
        ]
        offset = self._step_offsets[key]
        if offset >= len(matching):
            raise RuntimeError(
                f"ADK_WEB_STEP_MISMATCH: no remaining {role.value}/{schema.__name__} node"
            )
        self._step_offsets[key] += 1
        return self._agents[matching[offset].agent_name]

    async def _run_agent(
        self,
        agent: LlmAgent,
        schema: type[BaseModel],
        prompt: str,
    ) -> object:
        self._current_agent_name = agent.name
        request_content = types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"Return exactly one JSON object matching {schema.__name__}. "
                        "Use exact field names and enum values. Do not use Markdown, "
                        "an introduction, trailing explanation, or extra fields. "
                        "Call a domain tool only when required evidence is missing.\n\n" + prompt
                    )
                )
            ],
        )
        parent_context = self._invocation_context.model_copy(
            update={"user_content": request_content}
        )
        selector = _RunOutputSelector(agent_name=agent.name, schema=schema)
        async with asyncio.timeout(self.settings.agent_llm_timeout_seconds):
            async for event in agent.run_async(parent_context):
                safe_event = _without_thought_parts(event)
                if safe_event.usage_metadata is not None:
                    self.llm_call_count += 1
                await self._bridge.publish(safe_event)
                selector.observe(safe_event)
        return selector.result()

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


class UrbanGreenLiveTraceWorkflow(BaseAgent):
    """Common-invocation ADK Web shell around the existing live application service."""

    project_root: Path
    configured_llm_call_limit: int
    configured_min_llm_interval_seconds: float

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[AdkEvent, None]:
        settings = load_settings(AppMode.LIVE)
        ctx.run_config = _adk_web_run_config(
            ctx.run_config,
            configured_limit=self.configured_llm_call_limit,
        )
        request = normalized_request_from_web_message(_message_text(ctx.user_content))
        output = invocation_output_directory(
            self.project_root,
            session_id=ctx.session.id,
            invocation_id=ctx.invocation_id,
        )
        output.mkdir(parents=True, exist_ok=False)
        write_json_atomic(output / "normalized_request.json", request)

        bridge = _TraceBridge()
        recorder = WorkflowEventRecorder(
            ctx.invocation_id,
            output,
            AgentProvider.LIVE_GEMINI,
            ctx.session.id,
            ctx.invocation_id,
            terminal=False,
        )
        role_agents = {
            agent.name: agent for agent in self.sub_agents if isinstance(agent, LlmAgent)
        }
        final_agents = [
            agent
            for agent in self.sub_agents
            if isinstance(agent, DeterministicCoordinatorFinalAgent)
        ]
        if len(final_agents) != 1:
            raise RuntimeError(
                "ADK_WEB_GRAPH_INVALID: exactly one deterministic coordinator_final is required"
            )
        provider = AdkWebDecisionProvider(
            settings,
            project_root=self.project_root,
            invocation_context=ctx,
            agents=role_agents,
            final_agent=final_agents[0],
            bridge=bridge,
            model_name=_MODEL_NAME,
        )
        service = AgentWorkflowService(
            request=request,
            provider=provider,
            settings=settings,
            recorder=recorder,
            output=output,
        )
        service.gateway = TraceMcpAgentGateway(
            recorder,
            timeout_seconds=settings.mcp_request_timeout_seconds,
            optimizer_timeout_seconds=settings.mcp_optimizer_timeout_seconds,
            startup_timeout_seconds=settings.mcp_startup_timeout_seconds,
            invocation_id=ctx.invocation_id,
            bridge=bridge,
        )

        async def execute() -> WorkflowResult:
            try:
                return await service.execute()
            finally:
                _INVOCATION_RATE_LIMITERS.unregister(ctx.invocation_id)
                await bridge.close()

        _INVOCATION_RATE_LIMITERS.register(
            ctx.invocation_id,
            AdkWebModelRateLimiter(self.configured_min_llm_interval_seconds),
        )
        task = asyncio.create_task(execute())
        try:
            while True:
                queued = await bridge.queue.get()
                if queued is None:
                    break
                try:
                    yield queued.event
                finally:
                    queued.processed.set()
            result = await task
        except Exception as error:
            if not task.done():
                task.cancel()
            code = _safe_error_code(error)
            _write_web_failure_diagnostic(
                output,
                provider,
                error_code=code,
                configured_limit=self.configured_llm_call_limit,
                configured_min_interval_seconds=self.configured_min_llm_interval_seconds,
                error=error,
            )
            if code == "MCP_TOOL_TIMEOUT":
                error_message = (
                    "Die lokale Optimierung hat das konfigurierte Zeitlimit überschritten."
                )
            elif code == "TOOL_RESULT_SCHEMA_ERROR":
                error_message = (
                    "A local tool result did not match the validated application schema."
                )
            elif code == "MODEL_RATE_LIMIT":
                error_message = (
                    "Gemini rate limit reached; wait before starting one new invocation."
                )
            else:
                error_message = (
                    "Development trace workflow failed; inspect redacted local artifacts."
                )
            yield AdkEvent(
                invocation_id=ctx.invocation_id,
                author=self.name,
                error_code=code,
                error_message=error_message,
            )
            raise RuntimeError(f"{code}: {error_message}") from error

        _write_web_result(output, result, service)
        relative_output = output.relative_to(self.project_root).as_posix()
        yield AdkEvent(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "Guided live workflow completed. "
                            f"Validated artifacts: {relative_output}"
                        )
                    )
                ],
            ),
            output={
                "status": "completed",
                "run_directory": relative_output,
                "llm_call_count": result.llm_call_count,
                "tool_call_count": len(service.gateway.records),
                "revision_count": result.revision_count,
            },
        )


def _message_text(content: types.Content | None) -> str:
    if content is None or not content.parts:
        raise ValueError("ADK_WEB_REQUEST_INVALID: missing user message")
    text = " ".join(part.text for part in content.parts if part.text and not part.thought)
    if not text.strip():
        raise ValueError("ADK_WEB_REQUEST_INVALID: missing text prompt")
    return text


def _adk_web_run_config(
    current: RunConfig | None,
    *,
    configured_limit: int,
) -> RunConfig:
    """Apply the validated hard development limit to the shared invocation."""
    return (
        RunConfig(max_llm_calls=configured_limit)
        if current is None
        else current.model_copy(update={"max_llm_calls": configured_limit})
    )


def _safe_error_code(error: BaseException) -> str:
    if find_analyst_metric_mismatch(error) is not None:
        return "ANALYST_METRIC_MISMATCH"
    if find_tool_result_schema_error(error) is not None:
        return "TOOL_RESULT_SCHEMA_ERROR"
    if _find_model_rate_limit(error) is not None:
        return "MODEL_RATE_LIMIT"
    if _contains_llm_call_limit(error):
        return "LLM_CALL_LIMIT"
    if find_mcp_tool_timeout(error) is not None:
        return "MCP_TOOL_TIMEOUT"
    candidate = str(error).split(":", 1)[0]
    return (
        candidate
        if candidate.replace("_", "").isalnum() and candidate.upper() == candidate
        else "ADK_WEB_WORKFLOW_ERROR"
    )


@dataclass(frozen=True)
class _ModelRateLimitInfo:
    retry_after_seconds: float | None


def _find_model_rate_limit(error: BaseException) -> _ModelRateLimitInfo | None:
    """Find a typed HTTP 429/resource-exhausted failure through exception chains."""
    for current in _walk_exception_chain(error):
        code = getattr(current, "code", None)
        status = getattr(current, "status", None)
        has_google_status = (
            isinstance(current, genai_errors.APIError) or code is not None or status is not None
        )
        is_rate_limit = code == 429 or (
            isinstance(status, str) and status.upper() == "RESOURCE_EXHAUSTED"
        )
        if has_google_status and is_rate_limit:
            return _ModelRateLimitInfo(retry_after_seconds=_extract_retry_after_seconds(current))
    return None


def _contains_llm_call_limit(error: BaseException) -> bool:
    return any(
        isinstance(current, LlmCallsLimitExceededError) for current in _walk_exception_chain(error)
    )


def _walk_exception_chain(error: BaseException) -> tuple[BaseException, ...]:
    pending = [error]
    seen: set[int] = set()
    found: list[BaseException] = []
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return tuple(found)


def _extract_retry_after_seconds(error: BaseException) -> float | None:
    details = getattr(error, "details", None)
    retry_after = _find_retry_delay(details)
    if retry_after is not None:
        return retry_after
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if isinstance(headers, Mapping):
        return _parse_retry_delay(headers.get("retry-after", headers.get("Retry-After")))
    return None


def _find_retry_delay(value: object) -> float | None:
    if isinstance(value, Mapping):
        for key in ("retryDelay", "retry_delay", "retryAfter", "retry_after"):
            if key in value:
                parsed = _parse_retry_delay(value[key])
                if parsed is not None:
                    return parsed
        for nested in value.values():
            parsed = _find_retry_delay(nested)
            if parsed is not None:
                return parsed
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for nested in value:
            parsed = _find_retry_delay(nested)
            if parsed is not None:
                return parsed
    return None


def _parse_retry_delay(value: object) -> float | None:
    seconds: float | None = None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        matched = _RETRY_DELAY_PATTERN.fullmatch(value.strip())
        if matched is not None:
            seconds = float(matched.group("seconds"))
    elif isinstance(value, Mapping):
        raw_seconds = value.get("seconds", 0)
        raw_nanos = value.get("nanos", 0)
        if isinstance(raw_seconds, (int, float)) and isinstance(raw_nanos, (int, float)):
            seconds = float(raw_seconds) + float(raw_nanos) / 1_000_000_000
    else:
        raw_seconds = getattr(value, "seconds", None)
        raw_nanos = getattr(value, "nanos", 0)
        if isinstance(raw_seconds, (int, float)) and isinstance(raw_nanos, (int, float)):
            seconds = float(raw_seconds) + float(raw_nanos) / 1_000_000_000
    if seconds is None or not 0 <= seconds <= 86_400:
        return None
    return seconds


def _write_web_result(
    output: Path,
    result: WorkflowResult,
    service: AgentWorkflowService,
) -> None:
    write_json_atomic(
        output / "adk_web_result.json",
        {
            "coordinator_plan": result.coordinator_plan,
            "planner_proposals": result.proposals,
            "audit_reports": result.audit_reports,
            "layout_evaluations": result.layout_evaluations,
            "climate_analysis": result.climate_analysis,
            "coordinator_final_decision": result.final_decision,
            "final_layout": result.final_layout,
            "final_metrics": result.final_metrics,
            "reference_comparison": result.reference_comparison,
            "agent_call_count": result.agent_call_count,
            "llm_call_count": result.llm_call_count,
            "tool_call_count": len(service.gateway.records),
            "revision_count": result.revision_count,
        },
    )
    for record in service.gateway.records:
        append_jsonl(output / "tool_calls.jsonl", record)


def _write_web_failure_diagnostic(
    output: Path,
    provider: AdkWebDecisionProvider,
    *,
    error_code: str | None = None,
    configured_limit: int | None = None,
    configured_min_interval_seconds: float | None = None,
    error: BaseException | None = None,
) -> None:
    """Persist only bounded diagnostics without prompts or model responses."""
    if provider.last_diagnostic is not None:
        write_json_atomic(output / "invalid_agent_output.json", provider.last_diagnostic)
    if error_code == "LLM_CALL_LIMIT":
        if configured_limit is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: configured limit is required")
        write_json_atomic(
            output / "llm_call_limit.json",
            AdkWebLlmLimitDiagnostic(
                configured_limit=configured_limit,
                consumed_calls=provider.llm_call_count,
                role=(
                    provider._current_role.value
                    if provider._current_role is not None
                    else "technical_workflow"
                ),
                workflow_phase=provider._current_agent_name or "adk_web_workflow",
            ),
        )
    if error_code == "MODEL_RATE_LIMIT":
        if error is None or configured_min_interval_seconds is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: rate-limit context is required")
        rate_limit = _find_model_rate_limit(error)
        if rate_limit is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: model rate limit is missing")
        write_json_atomic(
            output / "model_rate_limit.json",
            AdkWebModelRateLimitDiagnostic(
                model=provider.model_name,
                role=(
                    provider._current_role.value
                    if provider._current_role is not None
                    else "technical_workflow"
                ),
                workflow_phase=provider._current_agent_name or "adk_web_workflow",
                configured_min_interval_seconds=configured_min_interval_seconds,
                consumed_llm_calls=provider.llm_call_count,
                retry_after_seconds=rate_limit.retry_after_seconds,
            ),
        )
    if error_code == "ANALYST_METRIC_MISMATCH":
        if error is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: mismatch error is required")
        mismatch = find_analyst_metric_mismatch(error)
        if mismatch is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: mismatch context is missing")
        write_json_atomic(
            output / "analyst_metric_mismatch.json",
            AnalystMetricMismatchDiagnostic.model_validate(mismatch),
        )
    if error_code == "TOOL_RESULT_SCHEMA_ERROR":
        if error is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: tool schema error is required")
        diagnostic = find_tool_result_schema_error(error)
        if diagnostic is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: tool schema context is missing")
        write_json_atomic(
            output / "tool_result_schema_error.json",
            ToolResultSchemaDiagnostic.model_validate(diagnostic),
        )
    if error_code == "MCP_TOOL_TIMEOUT":
        if error is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: timeout error is required")
        timeout = find_mcp_tool_timeout(error)
        if timeout is None or timeout.workflow_phase is None or timeout.role is None:
            raise RuntimeError("ADK_WEB_DIAGNOSTIC_INVALID: timeout context is incomplete")
        write_json_atomic(
            output / "mcp_tool_timeout.json",
            McpToolTimeoutDiagnostic(
                tool_name=timeout.tool_name,
                configured_timeout_seconds=timeout.configured_timeout_seconds,
                elapsed_seconds=timeout.elapsed_seconds,
                workflow_phase=timeout.workflow_phase,
                role=timeout.role,
            ),
        )


def build_root_agent(
    web_settings: AdkWebSettings | None = None,
) -> UrbanGreenLiveTraceWorkflow:
    """Construct the discoverable development workflow without starting any I/O."""
    configured_web_settings = web_settings or load_adk_web_settings()
    agents: list[BaseAgent] = []
    for step in TRACE_STEPS:
        if step.transport == "deterministic":
            agents.append(
                DeterministicCoordinatorFinalAgent(
                    name=step.agent_name,
                    description=step.description,
                    sub_agents=[],
                )
            )
            continue
        tools = []
        if step.tool_names:
            tools = [
                create_adk_mcp_toolset(
                    step.role,
                    timeout_seconds=float(
                        Settings.model_fields["mcp_request_timeout_seconds"].default
                    ),
                    project_root=_PROJECT_ROOT,
                )
            ]
        agents.append(
            LlmAgent(
                name=step.agent_name,
                description=step.description,
                model=Gemini(model=_MODEL_NAME),
                instruction=load_role_prompt(step.role),
                tools=tools,
                include_contents="none",
                mode="chat",
                output_schema=step.output_schema,
                before_model_callback=_INVOCATION_RATE_LIMITERS.before_model_callback,
                disallow_transfer_to_parent=True,
                disallow_transfer_to_peers=True,
                timeout=float(Settings.model_fields["agent_llm_timeout_seconds"].default),
                generate_content_config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=int(Settings.model_fields["agent_max_output_tokens"].default),
                ),
            )
        )
    return UrbanGreenLiveTraceWorkflow(
        name="urban_green_live_workflow",
        description=("Development-only guided live workflow with visible role and MCP traces."),
        sub_agents=agents,
        project_root=_PROJECT_ROOT,
        configured_llm_call_limit=configured_web_settings.max_llm_calls,
        configured_min_llm_interval_seconds=(configured_web_settings.min_llm_interval_seconds),
    )
