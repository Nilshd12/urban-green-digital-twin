"""Offline release audit and presentation replay support.

This module never loads ``.env``, starts MCP subprocesses, or calls a model.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent
from google.adk.events import Event as AdkEvent
from google.adk.runners import RunConfig
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools.set_model_response_tool import SetModelResponseTool
from google.genai import types
from pydantic import BaseModel

from adk_apps.urban_green_live.contracts import (
    PRESENTATION_PROMPT,
    TRACE_STEPS,
    AdkWebSettings,
    normalized_request_from_web_message,
)
from adk_apps.urban_green_live.workflow import (
    AdkWebDecisionProvider,
    DeterministicCoordinatorFinalAgent,
    build_root_agent,
)
from urban_green_digital_twin.agents.models import (
    AgentProvider,
    AgentRunState,
    AgentToolCallRecord,
    AuditorAssessmentOutput,
    ClimateAssessmentOutput,
    CoordinatorFinalAssessmentOutput,
    CoordinatorPlanOutput,
    PlannerProposalOutput,
    PlannerRevisionOutput,
)
from urban_green_digital_twin.agents.permissions import AgentRole, authorize_tool
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder, append_jsonl
from urban_green_digital_twin.agents.session import (
    _build_manifest,
    _write_result_artifacts,
    verify_agent_manifest,
    write_json_atomic,
    write_status,
)
from urban_green_digital_twin.agents.workflow import AgentWorkflowService, WorkflowResult
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.models import DISCLAIMER
from urban_green_digital_twin.events import EventStatus, EventType
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse

EXPECTED_TRACE_ORDER = (
    "coordinator_plan",
    "urban_planner_initial",
    "auditor_initial",
    "urban_planner_revision",
    "auditor_approval",
    "climate_analyst",
    "coordinator_final",
)
LLM_SCHEMA_TYPES = (
    CoordinatorPlanOutput,
    PlannerProposalOutput,
    PlannerRevisionOutput,
    AuditorAssessmentOutput,
    ClimateAssessmentOutput,
)
LEGACY_FINAL_SCHEMA = CoordinatorFinalAssessmentOutput
RISKY_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "additional_properties",
        "patternProperties",
        "unevaluatedProperties",
        "propertyNames",
    }
)
BRANCH_MATRIX = (
    ("01", "initial layout accepted without revision"),
    ("02", "initial rejection followed by accepted revision"),
    ("03", "missing model trees completed from ranked candidates"),
    ("04", "insufficient spatial candidates classified INFEASIBLE_REQUEST"),
    ("05", "insufficient budget classified as controlled domain failure"),
    ("06", "no valid revision candidate classified INFEASIBLE_REVISION"),
    ("07", "audited optimized layout may be selected"),
    ("08", "unaudited optimized layout cannot be selected"),
    ("09", "rejected optimized layout falls back to audited planner layout"),
    ("10", "MCP timeout is classified and safely persisted"),
    ("11", "LLM call limit is classified and safely persisted"),
    ("12", "model rate limit is classified without workflow retry"),
    ("13", "invalid structured output receives exactly one repair"),
    ("14", "final Coordinator uses zero LLM calls"),
)


@dataclass(frozen=True)
class SchemaAuditEntry:
    """One schema's factory and transport audit result."""

    schema_name: str
    transport: str
    factory_agents: tuple[str, ...]
    raw_risky_keys: tuple[str, ...]
    transported_risky_keys: tuple[str, ...]
    free_dictionary_paths: tuple[str, ...]
    recursive_references: bool
    json_serializable: bool
    repair_uses_same_schema: bool


@dataclass(frozen=True)
class ReplaySummary:
    """Bounded result of one complete offline presentation replay."""

    replay_index: int
    status: str
    tree_count: int
    revision_count: int
    llm_call_count: int
    final_llm_call_count: int
    selected_layout_id: str
    trace_order: tuple[str, ...]
    output: Path


class RecordingTraceBridge:
    """Non-blocking replay bridge with the same publish contract as ADK Web."""

    def __init__(self) -> None:
        self.events: list[AdkEvent] = []

    async def publish(self, event: AdkEvent) -> None:
        self.events.append(event)


class OfflineReplayAdkWebDecisionProvider(AdkWebDecisionProvider):
    """Replay validated role outputs through the real ADK Web provider gates."""

    def __init__(
        self,
        *,
        project_root: Path,
        root_agent: BaseAgent,
        values: Sequence[object],
        bridge: RecordingTraceBridge,
    ) -> None:
        llm_agents = {
            agent.name: agent for agent in root_agent.sub_agents if isinstance(agent, LlmAgent)
        }
        final_agents = [
            agent
            for agent in root_agent.sub_agents
            if isinstance(agent, DeterministicCoordinatorFinalAgent)
        ]
        if len(final_agents) != 1:
            raise AssertionError("release graph must contain one deterministic final agent")
        session_service = InMemorySessionService()
        session = Session(
            id="presentation-replay-session",
            appName="presentation-release",
            userId="offline-user",
        )
        invocation_context = InvocationContext(
            session_service=session_service,
            invocation_id="presentation-replay-invocation",
            agent=root_agent,
            user_content=types.Content(role="user", parts=[types.Part(text=PRESENTATION_PROMPT)]),
            session=session,
            run_config=RunConfig(max_llm_calls=12),
        )
        super().__init__(
            Settings(_env_file=None),
            project_root=project_root,
            invocation_context=invocation_context,
            agents=llm_agents,
            final_agent=final_agents[0],
            bridge=bridge,  # type: ignore[arg-type]
            model_name="gemini-offline-replay",
        )
        self._values = iter(values)
        self.model_calls_by_agent: Counter[str] = Counter()

    async def _run_agent(
        self,
        agent: LlmAgent,
        schema: type[BaseModel],
        prompt: str,
    ) -> object:
        del schema, prompt
        try:
            value = next(self._values)
        except StopIteration as error:
            raise AssertionError("offline replay has no remaining role output") from error
        self._current_agent_name = agent.name
        self.llm_call_count += 1
        self.model_calls_by_agent[agent.name] += 1
        await self._bridge.publish(
            AdkEvent(
                invocation_id=self._invocation_context.invocation_id,
                author=agent.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Validated offline replay output.")],
                ),
                output=value,
            )
        )
        return value


class PresentationReplayGateway:
    """Role-authorized replay of verified synthetic MCP result fixtures."""

    def __init__(
        self,
        recorder: WorkflowEventRecorder,
        fixture: Mapping[str, object],
    ) -> None:
        self.recorder = recorder
        self.fixture = fixture
        self.records: list[AgentToolCallRecord] = []
        self._audit_index = 0

    async def call(
        self,
        role: AgentRole,
        tool_name: str,
        request: dict[str, object],
        *,
        phase: str,
    ) -> ToolResponse:
        return (await self.call_many(role, [(tool_name, request)], phase=phase))[0]

    async def call_many(
        self,
        role: AgentRole,
        requests: Sequence[tuple[str, dict[str, object]]],
        *,
        phase: str,
    ) -> tuple[ToolResponse, ...]:
        responses: list[ToolResponse] = []
        for tool_name, request in requests:
            authorize_tool(role, tool_name)
            agent_name = "system" if role is AgentRole.TECHNICAL_WORKFLOW else role.value
            self.recorder.emit(
                EventType.TOOL_CALL_STARTED,
                EventStatus.STARTED,
                f"{tool_name} aus verifiziertem Offline-Replay gestartet",
                agent_name=agent_name,
                workflow_phase=phase,
                tool_name=tool_name,
                tool_input_summary={"keys": sorted(request)},
            )
            data = self._tool_data(tool_name, batched=len(requests) > 1)
            response = ToolResponse(
                tool_name=tool_name,
                ok=True,
                data=data,
                duration_ms=1,
            )
            record = AgentToolCallRecord(
                call_id=f"replay-tool-{len(self.records) + 1:02d}",
                run_id=self.recorder.run_id,
                agent_name=agent_name,
                tool_name=tool_name,
                started_at=datetime.now(UTC),
                duration_ms=1,
                succeeded=True,
                input_summary={"keys": sorted(request)},
                output_summary={"fixture_id": "presentation-release-replay-v1"},
            )
            self.records.append(record)
            self.recorder.emit(
                EventType.TOOL_CALL_FINISHED,
                EventStatus.SUCCEEDED,
                f"{tool_name} aus verifiziertem Offline-Replay abgeschlossen",
                agent_name=agent_name,
                workflow_phase=phase,
                tool_name=tool_name,
                tool_input_summary=record.input_summary,
                tool_output_summary=record.output_summary,
                duration_ms=1,
            )
            responses.append(response)
        return tuple(responses)

    def _tool_data(self, tool_name: str, *, batched: bool) -> dict[str, object]:
        tools = _mapping(self.fixture["tool_results"])
        profiles = _mapping(tools["metric_profiles"])
        if tool_name in {"load_scenario", "get_map_state", "detect_heat_islands"}:
            return dict(_mapping(tools[tool_name]))
        if tool_name == "propose_candidate_cells":
            return {"candidates": [_candidate(item) for item in _sequence(tools["candidates"])]}
        if tool_name == "validate_tree_layout":
            audits = _sequence(tools["audits"])
            if self._audit_index >= len(audits):
                raise AssertionError("offline replay received an unexpected extra audit")
            audit = dict(_mapping(audits[self._audit_index]))
            self._audit_index += 1
            return audit
        if tool_name == "optimize_tree_layout":
            optimizer = dict(_mapping(tools["optimizer"]))
            optimizer.update(
                {
                    "baseline_metrics": _metrics(_mapping(profiles["baseline"])),
                    "example_metrics": _metrics(_mapping(profiles["planner"])),
                    "optimized_metrics": _metrics(_mapping(profiles["optimized"])),
                }
            )
            return optimizer
        if tool_name == "simulate_temperature":
            return {"metrics": _metrics(_mapping(profiles["planner"]))}
        if tool_name == "evaluate_tree_layout":
            evaluation = dict(_mapping(tools["evaluation"]))
            evaluation["metrics"] = _metrics(_mapping(profiles["planner"]))
            return evaluation
        if tool_name == "compare_scenarios":
            key = "planner_comparison" if batched else "optimized_comparison"
            return dict(_mapping(tools[key]))
        raise AssertionError(f"offline replay has no fixture for {tool_name}")


def audit_output_schemas(project_root: Path) -> tuple[SchemaAuditEntry, ...]:
    """Audit raw schemas and their actual ADK factory transport without I/O."""
    del project_root
    root = build_root_agent(
        AdkWebSettings(
            _env_file=None,
            max_llm_calls=12,
            min_llm_interval_seconds=0,
        )
    )
    nodes = {agent.name: agent for agent in root.sub_agents}
    entries: list[SchemaAuditEntry] = []
    for schema in (*LLM_SCHEMA_TYPES, LEGACY_FINAL_SCHEMA):
        raw = schema.model_json_schema()
        json.dumps(raw, ensure_ascii=False)
        raw_risky = _found_keys(raw, RISKY_SCHEMA_KEYS)
        free_dicts = _free_dictionary_paths(raw)
        recursive = _has_recursive_ref(raw)
        matching_steps = tuple(
            step
            for step in TRACE_STEPS
            if step.output_schema is schema and step.transport == "set_model_response"
        )
        if matching_steps:
            declarations = [
                SetModelResponseTool(schema)
                ._get_declaration()
                .model_dump(mode="json", by_alias=True, exclude_none=True)
                for _ in matching_steps
            ]
            for declaration in declarations:
                json.dumps(declaration, ensure_ascii=False)
            transported_risky = tuple(
                sorted(
                    {
                        key
                        for declaration in declarations
                        for key in _found_keys(declaration, RISKY_SCHEMA_KEYS)
                    }
                )
            )
            transport = "set_model_response"
            factory_agents = tuple(step.agent_name for step in matching_steps)
            for step in matching_steps:
                node = nodes[step.agent_name]
                if not isinstance(node, LlmAgent) or node.output_schema is not schema:
                    raise AssertionError(f"{step.agent_name} bypasses the real LlmAgent factory")
                if not node.tools:
                    raise AssertionError(f"{step.agent_name} would use native response_schema")
                if node.generate_content_config.response_schema is not None:
                    raise AssertionError(f"{step.agent_name} embeds a native response_schema")
        else:
            transported_risky = ()
            transport = "unused_legacy_final_schema"
            factory_agents = ()
        entries.append(
            SchemaAuditEntry(
                schema_name=schema.__name__,
                transport=transport,
                factory_agents=factory_agents,
                raw_risky_keys=raw_risky,
                transported_risky_keys=transported_risky,
                free_dictionary_paths=free_dicts,
                recursive_references=recursive,
                json_serializable=True,
                repair_uses_same_schema=schema in LLM_SCHEMA_TYPES,
            )
        )
    final_step = next(step for step in TRACE_STEPS if step.agent_name == "coordinator_final")
    final_node = nodes[final_step.agent_name]
    if (
        final_step.transport != "deterministic"
        or isinstance(final_node, LlmAgent)
        or not isinstance(final_node, DeterministicCoordinatorFinalAgent)
    ):
        raise AssertionError("coordinator_final is not the deterministic factory node")
    return tuple(entries)


async def run_presentation_replay(
    project_root: Path,
    output: Path,
    *,
    replay_index: int,
) -> ReplaySummary:
    """Run one complete presentation path with no external calls."""
    fixture = _load_fixture(project_root)
    request = normalized_request_from_web_message(str(fixture["prompt"]))
    output.mkdir(parents=True, exist_ok=False)
    root = build_root_agent(
        AdkWebSettings(
            _env_file=None,
            max_llm_calls=12,
            min_llm_interval_seconds=0,
        )
    )
    bridge = RecordingTraceBridge()
    model_outputs = _mapping(fixture["model_outputs"])
    values = [
        model_outputs["coordinator_plan"],
        model_outputs["urban_planner_initial"],
        model_outputs["auditor_initial"],
        model_outputs["urban_planner_revision"],
        model_outputs["auditor_approval"],
        model_outputs["climate_analyst"],
    ]
    provider = OfflineReplayAdkWebDecisionProvider(
        project_root=project_root,
        root_agent=root,
        values=values,
        bridge=bridge,
    )
    run_id = f"presentation-replay-{replay_index:02d}"
    session_id = f"presentation-session-{replay_index:02d}"
    invocation_id = provider._invocation_context.invocation_id
    recorder = WorkflowEventRecorder(
        run_id,
        output,
        AgentProvider.LIVE_GEMINI,
        session_id,
        invocation_id,
        terminal=False,
    )
    write_json_atomic(
        output / "planning_request.json",
        {
            "schema_version": "1.0.0",
            "user_request": request.user_request,
            "disclaimer": DISCLAIMER,
            "offline_replay_fixture": fixture["fixture_id"],
        },
    )
    write_json_atomic(output / "normalized_request.json", request)
    service = AgentWorkflowService(
        request=request,
        provider=provider,
        settings=Settings(_env_file=None),
        recorder=recorder,
        output=output,
    )
    service.gateway = PresentationReplayGateway(recorder, fixture)  # type: ignore[assignment]
    result = await service.execute()
    for event in bridge.events:
        append_jsonl(output / "adk_events.jsonl", event)
    _write_result_artifacts(output, result, service)
    write_status(
        output,
        run_id,
        AgentProvider.LIVE_GEMINI,
        AgentRunState.COMPLETED,
        "completed",
        "Offline-Präsentationsreplay abgeschlossen",
        llm_calls=result.llm_call_count,
        tool_calls=len(service.gateway.records),
        revisions=result.revision_count,
        model="gemini-offline-replay",
        session_id=session_id,
        workflow=request.workflow.value,
    )
    manifest = _build_manifest(
        output,
        result,
        run_id,
        AgentProvider.LIVE_GEMINI,
        "gemini-offline-replay",
        session_id,
        invocation_id,
    )
    write_json_atomic(output / "agent_run_manifest.json", manifest)
    _assert_replay_acceptance(result, service, provider, bridge, output)
    return ReplaySummary(
        replay_index=replay_index,
        status="completed",
        tree_count=len(result.final_layout),
        revision_count=result.revision_count,
        llm_call_count=result.llm_call_count,
        final_llm_call_count=provider.model_calls_by_agent["coordinator_final"],
        selected_layout_id=result.final_decision.selected_layout_id,
        trace_order=tuple(event.author for event in bridge.events),
        output=output,
    )


def _assert_replay_acceptance(
    result: WorkflowResult,
    service: AgentWorkflowService,
    provider: OfflineReplayAdkWebDecisionProvider,
    bridge: RecordingTraceBridge,
    output: Path,
) -> None:
    if len(result.final_layout) != 6 or result.revision_count < 1:
        raise AssertionError("presentation replay missed the six-tree revision path")
    if len(result.audit_reports) < 2 or not result.audit_reports[-1].approved:
        raise AssertionError("presentation replay lacks the successful second audit")
    selected = next(
        item
        for item in result.layout_evaluations
        if item.layout_id == result.final_decision.selected_layout_id
    )
    if not selected.audit_approved or not result.final_decision.approved:
        raise AssertionError("presentation replay selected an unaudited layout")
    if result.final_decision.final_next_action != "completed":
        raise AssertionError("presentation replay has the wrong final action")
    trace_order = tuple(event.author for event in bridge.events)
    if trace_order != EXPECTED_TRACE_ORDER:
        raise AssertionError(f"unexpected ADK trace order: {trace_order}")
    if provider.model_calls_by_agent["coordinator_final"] != 0:
        raise AssertionError("coordinator_final performed an LLM call")
    if result.llm_call_count != 6:
        raise AssertionError(f"expected six replayed LLM role calls, got {result.llm_call_count}")
    if any(event.error is not None for event in service.recorder.events):
        raise AssertionError("presentation replay contains a workflow error event")
    required = {
        "agent_run_manifest.json",
        "adk_events.jsonl",
        "audit_reports.json",
        "climate_analysis.json",
        "coordinator_final_decision.json",
        "event_log.jsonl",
        "final_layout.json",
        "final_metrics.json",
        "layout_evaluations.json",
        "planner_proposals.json",
        "status.json",
        "tool_calls.jsonl",
    }
    missing = sorted(name for name in required if not (output / name).is_file())
    if missing:
        raise AssertionError(f"presentation replay artifacts missing: {missing}")
    if not verify_agent_manifest(output):
        raise AssertionError("presentation replay artifact manifest is invalid")
    _assert_artifacts_safe_and_serializable(output)


def _assert_artifacts_safe_and_serializable(output: Path) -> None:
    forbidden = ("GOOGLE_API_KEY", "api_key", "authorization:", "bearer ", "AQ.")
    for path in output.iterdir():
        if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8")
        lowered = text.casefold()
        if any(token.casefold() in lowered for token in forbidden):
            raise AssertionError(f"secret-like content found in {path.name}")
        if path.suffix == ".json":
            json.loads(text)
        else:
            for line in text.splitlines():
                json.loads(line)


def _load_fixture(project_root: Path) -> dict[str, object]:
    path = project_root / "tests/fixtures/agents/presentation_replay.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("synthetic") is not True:
        raise AssertionError("presentation replay fixture must be explicitly synthetic")
    if fixture.get("prompt") != PRESENTATION_PROMPT:
        raise AssertionError("presentation replay fixture prompt changed")
    if not fixture.get("verified_by"):
        raise AssertionError("presentation replay fixture lacks verification references")
    return fixture


def _candidate(value: object) -> dict[str, object]:
    item = _mapping(value)
    return {
        "candidate_id": item["id"],
        "position": {"row": item["row"], "col": item["col"]},
        "allowed_species": ["SMALL", "MEDIUM", "LARGE"],
        "score": {
            "local_temperature": 0.8,
            "heat_island_proximity": 0.8,
            "important_path_proximity": 0.7,
            "unshaded_potential": 0.8,
            "spatial_distribution": 0.8,
            "canopy_influence": 0.7,
            "total": 0.77,
        },
        "local_temperature_c": item["local_temperature_c"],
        "distance_to_important_path_m": item["distance_to_important_path_m"],
        "existing_shadow_fraction": 0.1,
    }


def _metrics(profile: Mapping[str, object]) -> dict[str, object]:
    mean = float(profile["mean"])
    p95 = float(profile["p95"])
    hot_area = float(profile["hot_area_m2"])
    path_mean = float(profile["path_mean"])
    shade = float(profile["shade"])
    added_trees = int(profile["added_trees"])
    baseline = added_trees == 0
    return {
        "modeled_quantity": "modeled_urban_surface_temperature",
        "time_series": [
            {
                "hour": 12.0,
                "mean_temperature_c": mean,
                "max_temperature_c": p95 + 4,
                "min_temperature_c": 25.0,
                "hot_area_fraction": hot_area / 8000,
                "hot_area_m2": hot_area,
                "important_path_mean_temperature_c": path_mean,
                "important_path_max_temperature_c": path_mean + 2,
                "important_path_shade_fraction": shade,
            }
        ],
        "peak_mean_hour": 17.5,
        "peak_mean_temperature_c": mean + 3,
        "peak_local_hour": 18.0,
        "peak_local_temperature_c": p95 + 4,
        "daily_mean_temperature_c": mean - 3,
        "daily_max_temperature_c": p95 + 4,
        "daily_min_temperature_c": 25.0,
        "mean_surface_temperature_12_18_c": mean,
        "surface_temperature_p95_c": p95,
        "surface_temperature_p99_c": p95 + 2,
        "maximum_hot_area_m2": hot_area,
        "maximum_hot_area_fraction": hot_area / 8000,
        "hot_area_change_vs_baseline_m2": 0.0 if baseline else hot_area - 2700,
        "cooling_effect_p95_c": 0.0 if baseline else 52.0 - p95,
        "mean_cooling_in_influenced_cells_c": 0.0 if baseline else 0.2,
        "important_path_mean_surface_temperature_12_18_c": path_mean,
        "important_path_shade_fraction_12_18": shade,
        "final_mean_temperature_c": mean + 1,
        "final_max_temperature_c": p95,
        "final_min_temperature_c": 30.0,
        "maximum_cooling_effect_c": 0.0 if baseline else 2.0,
        "average_cooling_effect_c": 0.0 if baseline else 0.3,
        "existing_tree_count": 4,
        "added_tree_count": added_trees,
    }


def _found_keys(value: object, targets: frozenset[str]) -> tuple[str, ...]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if key in targets:
                found.add(key)
            found.update(_found_keys(nested, targets))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for nested in value:
            found.update(_found_keys(nested, targets))
    return tuple(sorted(found))


def _free_dictionary_paths(value: object, path: str = "$") -> tuple[str, ...]:
    found: list[str] = []
    if isinstance(value, Mapping):
        additional = value.get("additionalProperties")
        if additional is True or isinstance(additional, Mapping):
            found.append(path)
        for key, nested in value.items():
            found.extend(_free_dictionary_paths(nested, f"{path}.{key}"))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            found.extend(_free_dictionary_paths(nested, f"{path}[{index}]"))
    return tuple(found)


def _has_recursive_ref(schema: Mapping[str, object]) -> bool:
    definitions = _mapping(schema.get("$defs", {}))
    graph: dict[str, set[str]] = {}
    for name, definition in definitions.items():
        refs = _collect_refs(definition)
        graph[str(name)] = {
            ref.removeprefix("#/$defs/") for ref in refs if ref.startswith("#/$defs/")
        }

    def visits(node: str, path: frozenset[str]) -> bool:
        if node in path:
            return True
        return any(visits(child, path | {node}) for child in graph.get(node, set()))

    return any(visits(node, frozenset()) for node in graph)


def _collect_refs(value: object) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, Mapping):
        ref = value.get("$ref")
        if isinstance(ref, str):
            refs.add(ref)
        for nested in value.values():
            refs.update(_collect_refs(nested))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for nested in value:
            refs.update(_collect_refs(nested))
    return refs


def _mapping(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("fixture value must be an object")
    return value


def _sequence(value: object) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError("fixture value must be an array")
    return value
