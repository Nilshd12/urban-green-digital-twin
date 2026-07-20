"""Controlled agent workflow with mandatory audit and analysis gates."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from google.adk.agents import BaseAgent, InvocationContext
from google.adk.events import Event as AdkEvent
from google.genai import types
from pydantic import PrivateAttr

from urban_green_digital_twin.agents.event_mapper import map_adk_event, redacted_adk_event
from urban_green_digital_twin.agents.metric_payloads import simulation_metric_bundle
from urban_green_digital_twin.agents.models import (
    AgentHandoffRecord,
    AgentRunState,
    AnalystMetricMismatchDiagnostic,
    AuditFinding,
    AuditorAssessmentOutput,
    AuditorOutput,
    AuditReport,
    ClimateAnalysisReport,
    ClimateAssessmentOutput,
    ClimateTradeOffOutput,
    CoordinatorFinalAssessmentOutput,
    CoordinatorFinalDecision,
    CoordinatorPlan,
    CoordinatorPlanOutput,
    CorrectionRequest,
    LayoutSelectionCandidate,
    MetricComparison,
    NormalizedPlanningRequest,
    PlannerProposal,
    PlannerProposalOutput,
    PlannerRevision,
    PlannerRevisionOutput,
    PlannerTreeOutput,
    SimulationMetricBundle,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.planner_completion import complete_planner_output
from urban_green_digital_twin.agents.planner_revision import (
    InfeasibleRevisionError,
    merge_planner_revision,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import (
    McpAgentGateway,
    WorkflowEventRecorder,
    append_jsonl,
    new_handoff,
)
from urban_green_digital_twin.agents.structured_output import InvalidAgentOutputError
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.models import TreePlacement
from urban_green_digital_twin.events import EventStatus, EventType
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse
from urban_green_digital_twin.optimization.models import CandidateCell, OptimizationConfig

StatusCallback = Callable[[AgentRunState, str, str, int, int, int], None]


class AnalystMetricMismatchError(RuntimeError):
    """Terminal classification for a legacy model-owned climate metric."""

    def __init__(self, diagnostic: AnalystMetricMismatchDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(
            f"ANALYST_METRIC_MISMATCH: field={diagnostic.field} phase={diagnostic.workflow_phase}"
        )


def find_analyst_metric_mismatch(
    error: BaseException,
) -> AnalystMetricMismatchDiagnostic | None:
    """Find a safe mismatch diagnostic through chained or grouped exceptions."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, AnalystMetricMismatchError):
            return current.diagnostic
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


@dataclass(frozen=True)
class WorkflowResult:
    """Complete in-memory result used by persistence, CLI and worker adapters."""

    normalized_request: NormalizedPlanningRequest
    coordinator_plan: CoordinatorPlan
    proposals: tuple[PlannerProposal, ...]
    revisions: tuple[PlannerRevision, ...]
    audit_reports: tuple[AuditReport, ...]
    layout_evaluations: tuple[LayoutSelectionCandidate, ...]
    climate_analysis: ClimateAnalysisReport
    final_decision: CoordinatorFinalDecision
    final_layout: tuple[dict[str, Any], ...]
    final_metrics: dict[str, Any]
    reference_comparison: dict[str, Any]
    handoffs: tuple[AgentHandoffRecord, ...]
    agent_call_count: int
    llm_call_count: int
    revision_count: int
    started_at: datetime
    ended_at: datetime


class AgentWorkflowService:
    """Application-level controller; it never calculates scientific values itself."""

    def __init__(
        self,
        *,
        request: NormalizedPlanningRequest,
        provider: ScriptedDecisionProvider | LiveDecisionProvider,
        settings: Settings,
        recorder: WorkflowEventRecorder,
        output: Path,
        status_callback: StatusCallback | None = None,
        cancellation_file: Path | None = None,
    ) -> None:
        self.request = request
        self.provider = provider
        self.settings = settings
        self.recorder = recorder
        self.output = output
        self.status_callback = status_callback
        self.cancellation_file = cancellation_file
        self.loaded_scenario_id: str | None = None
        self.loaded_cell_size_m: float | None = None
        self.planner_ranked_candidates: tuple[CandidateCell, ...] = ()
        self.planner_candidate_ids_by_position: dict[tuple[int, int], str] = {}
        self.gateway = McpAgentGateway(
            recorder,
            timeout_seconds=settings.mcp_request_timeout_seconds,
            optimizer_timeout_seconds=settings.mcp_optimizer_timeout_seconds,
            startup_timeout_seconds=settings.mcp_startup_timeout_seconds,
        )
        self.handoffs: list[AgentHandoffRecord] = []
        self.agent_calls = 0
        if isinstance(provider, LiveDecisionProvider):
            provider.event_callback = self._record_adk_event

    async def execute(self) -> WorkflowResult:
        started_at = datetime.now(UTC)
        self._status(AgentRunState.RUNNING, "coordinator", "Workflow gestartet")
        self.recorder.emit(
            EventType.WORKFLOW_STARTED,
            EventStatus.STARTED,
            "Kontrollierter UrbanGreenAgentWorkflow gestartet",
            agent_name="system",
            workflow_phase="coordinator",
        )
        self._check_cancelled()
        coordinator_plan = await self._coordinator_plan()

        scenario_response = await self.gateway.call(
            AgentRole.COORDINATOR,
            "load_scenario",
            {"scenario_id": self.request.scenario_id},
            phase="scenario_and_baseline",
        )
        scenario = _require_data(scenario_response)
        loaded_scenario_id = scenario.get("scenario_id")
        if not isinstance(loaded_scenario_id, str) or not loaded_scenario_id:
            raise RuntimeError("INVALID_TOOL_OUTPUT: load_scenario returned no scenario_id")
        loaded_cell_size_m = scenario.get("cell_size_m")
        if (
            isinstance(loaded_cell_size_m, bool)
            or not isinstance(loaded_cell_size_m, int | float)
            or loaded_cell_size_m <= 0
        ):
            raise RuntimeError("INVALID_TOOL_OUTPUT: load_scenario returned no valid cell_size_m")
        self.loaded_scenario_id = loaded_scenario_id
        self.loaded_cell_size_m = float(loaded_cell_size_m)
        planner_tools = await self.gateway.call_many(
            AgentRole.URBAN_PLANNER,
            [
                ("get_map_state", {"scenario_id": self.request.scenario_id}),
                (
                    "detect_heat_islands",
                    {
                        "scenario_id": self.request.scenario_id,
                        "backend": "jax",
                        "seed": self.request.seed,
                        "threshold_c": 50.0,
                    },
                ),
                (
                    "propose_candidate_cells",
                    {
                        "scenario_id": self.request.scenario_id,
                        "backend": "jax",
                        "seed": self.request.seed,
                        "candidate_limit": 60,
                        "allowed_species": [item.value for item in self.request.allowed_species],
                    },
                ),
            ],
            phase="planning",
        )
        planner_evidence = [_require_data(item) for item in planner_tools]
        self.planner_ranked_candidates = _ranked_candidates(planner_evidence)
        self.planner_candidate_ids_by_position = {
            (candidate.position.row, candidate.position.col): candidate.candidate_id
            for candidate in self.planner_ranked_candidates
        }
        self._handoff("coordinator", "urban_planner", "Szenario und Kandidatenevidenz bereit")
        proposal = await self._initial_proposal(scenario, planner_evidence)
        proposals = [proposal]
        revisions: list[PlannerRevision] = []
        audits: list[AuditReport] = []

        approved = False
        for revision_round in range(self.request.max_revisions + 1):
            self._check_cancelled()
            self._handoff(
                "urban_planner",
                "auditor",
                f"Entwurf v{proposal.revision + 1} unabhängig prüfen",
                proposal=proposal,
            )
            report = await self._audit(proposal)
            audits.append(report)
            if report.approved:
                approved = True
                break
            if revision_round >= self.request.max_revisions:
                break
            self.recorder.emit(
                EventType.CORRECTION_ROUND_STARTED,
                EventStatus.STARTED,
                f"Korrekturrunde {revision_round + 1} gestartet",
                agent_name="urban_planner",
                workflow_phase="revision",
                proposal_id=proposal.proposal_id,
                revision=proposal.revision,
            )
            self._status(
                AgentRunState.REVISING,
                "revision",
                f"Planner revidiert {len(report.rejected_positions)} Positionen",
            )
            self._handoff(
                "auditor",
                "urban_planner",
                "Nur beanstandete Positionen ersetzen",
                proposal=proposal,
            )
            revised = await self._revision(proposal, report)
            revisions.append(revised)
            proposal = revised.proposal
            proposals.append(proposal)

        if not approved:
            raise RuntimeError("AUDIT_REJECTED: no valid layout within revision limit")
        self._handoff(
            "auditor",
            "climate_analyst",
            "Aktuell validiertes Layout simulieren und vergleichen",
            proposal=proposal,
        )
        analysis, layout_evaluations, comparison = await self._analyze(
            proposal,
            audits[-1],
        )
        selected_layout = _select_best_audited_layout(layout_evaluations)
        self._handoff(
            "climate_analyst",
            "coordinator",
            "Messwerte und Zielkonflikte zur finalen Entscheidung",
            proposal=proposal,
        )
        final = await self._final_decision(proposal, analysis, selected_layout)
        ended_at = datetime.now(UTC)
        self.recorder.emit(
            EventType.WORKFLOW_COMPLETED,
            EventStatus.SUCCEEDED,
            "Agentenworkflow mit Audit, Analyse und finaler Entscheidung beendet",
            agent_name="system",
            workflow_phase="completed",
            proposal_id=proposal.proposal_id,
            revision=proposal.revision,
        )
        self._status(AgentRunState.COMPLETED, "completed", "Workflow abgeschlossen")
        llm_calls = (
            self.provider.llm_call_count if isinstance(self.provider, LiveDecisionProvider) else 0
        )
        return WorkflowResult(
            normalized_request=self.request,
            coordinator_plan=coordinator_plan,
            proposals=tuple(proposals),
            revisions=tuple(revisions),
            audit_reports=tuple(audits),
            layout_evaluations=layout_evaluations,
            climate_analysis=analysis,
            final_decision=final,
            final_layout=tuple(tree.model_dump(mode="json") for tree in selected_layout.trees),
            final_metrics=selected_layout.raw_metrics,
            reference_comparison=comparison,
            handoffs=tuple(self.handoffs),
            agent_call_count=self.agent_calls,
            llm_call_count=llm_calls,
            revision_count=len(revisions),
            started_at=started_at,
            ended_at=ended_at,
        )

    async def _coordinator_plan(self) -> CoordinatorPlan:
        self._agent_started("coordinator", "Planungsauftrag normalisieren", "coordinator")
        if isinstance(self.provider, LiveDecisionProvider):
            output = await self.provider.decide(
                AgentRole.COORDINATOR,
                CoordinatorPlanOutput,
                "Plane ausschließlich die fachlichen Workflow-Schritte. Alle Requestwerte "
                "werden durch die Anwendung bereitgestellt und dürfen nicht erneut ausgegeben "
                "oder umbenannt werden. Insbesondere keine scenario_id, tree_count, "
                "budget_units, workflow, user_request, Limits oder erfundene Suffixe wie '-v1' "
                "zurückgeben. Rufe in diesem Coordinator-Schritt keine Domain-Tools auf. "
                "Autoritativer technischer Auftrag: "
                f"{self.request.model_dump_json()}",
                session_id=self.recorder.session_id,
                invocation_id=self.recorder.invocation_id,
            )
            plan = CoordinatorPlan.from_output(
                output,
                original_request=self.request,
            )
            if plan.normalized_request != self.request:
                raise RuntimeError("INVALID_AGENT_OUTPUT: coordinator changed fixed constraints")
        else:
            plan = CoordinatorPlan(
                request_id=f"request-{uuid4().hex[:10]}",
                normalized_request=self.request,
                workflow_steps=(
                    "scenario_and_baseline",
                    "planner",
                    "auditor",
                    "revision_if_required",
                    "climate_analysis",
                    "final_decision",
                ),
                decision_summary=(
                    "Explizite Eingaben übernommen; Auditor und Analyst sind Pflichtgates."
                ),
            )
        self._agent_completed("coordinator", "Auftrag normalisiert", "coordinator")
        return plan

    async def _initial_proposal(
        self, scenario: dict[str, Any], evidence: list[dict[str, Any]]
    ) -> PlannerProposal:
        self._agent_started("urban_planner", "Ersten Layoutentwurf erstellen", "planning")
        guided = self.request.workflow.value == "guided"
        if isinstance(self.provider, LiveDecisionProvider):
            prepared = (
                _planner_output_from_proposal(
                    ScriptedDecisionProvider().proposal(guided=True)
                ).model_dump(mode="json")
                if guided
                else None
            )
            output = await self.provider.decide(
                AgentRole.URBAN_PLANNER,
                PlannerProposalOutput,
                "Erzeuge ausschließlich PlannerProposalOutput über set_model_response. "
                f"Wähle exakt {self.request.tree_count} Bäume als Position, Baumart und kurze "
                "Evidenz. Gib keine scenario_id, Requestwerte, Revision, IDs, Kosten, "
                "abgeleiteten Listen oder Workflowaktion aus. Der Auditor entscheidet später "
                "über Annahme oder Korrektur; behaupte nicht, dass keine weiteren Schritte "
                "erforderlich sind. Rufe keine Domain-Tools auf; Szenario und "
                "Kandidatenevidenz sind vollständig bereitgestellt. Kein Markdown und kein "
                "Text außerhalb des JSON-Objekts. "
                "Bei guided ist der folgende fachliche Vorentwurf bewusst zur unabhängigen "
                "Prüfung vorgegeben; übernimm seine Baumentscheidungen vollständig. "
                f"Kontextscenario={scenario}; evidence={_trim_evidence(evidence)}; "
                f"prepared_output={prepared}",
                session_id=self.recorder.session_id,
                invocation_id=self.recorder.invocation_id,
            )
            proposal = self._complete_planner_output(output, revision_number=0)
        else:
            proposal = self.provider.proposal(guided=guided)
        self._validate_proposal_limits(proposal)
        self._agent_completed(
            "urban_planner", f"Entwurf v{proposal.revision + 1} erstellt", "planning", proposal
        )
        return proposal

    async def _audit(self, proposal: PlannerProposal) -> AuditReport:
        self._agent_started("auditor", "Harte Constraints vollständig prüfen", "audit")
        response = await self.gateway.call(
            AgentRole.AUDITOR,
            "validate_tree_layout",
            {
                "scenario_id": self.request.scenario_id,
                "trees": [tree.to_placement().model_dump(mode="json") for tree in proposal.trees],
                "budget_units": self.request.budget_units,
                "tree_count": self.request.tree_count,
            },
            phase="audit",
        )
        tool_reference = self.gateway.records[-1].call_id
        authoritative_audit = _auditor_output_from_tool(
            proposal, _require_data(response), tool_reference
        )
        if isinstance(self.provider, LiveDecisionProvider):
            assessment = await self.provider.decide(
                AgentRole.AUDITOR,
                AuditorAssessmentOutput,
                "Erzeuge ausschließlich AuditorAssessmentOutput über set_model_response. "
                "Fasse die fachliche Bedeutung des maßgeblichen Toolergebnisses kurz und "
                "nachvollziehbar zusammen. Gib keine proposal_id, approval-Flags, "
                "tool_result_reference, Positionen, Verletzungscodes, rejected_tree_ids, "
                "correction_request_id oder Workflowaktionen aus; diese Werte setzt die "
                "Anwendung autoritativ. Verwende keine Platzhalter wie 'none', 'null' oder "
                "'n/a'. Rufe keine Domain-Tools auf; das maßgebliche Validierungsergebnis ist "
                "vollständig bereitgestellt. Kein Markdown und kein Text außerhalb des "
                "JSON-Objekts. "
                f"authoritative_context={_auditor_assessment_context(authoritative_audit)}",
                session_id=self.recorder.session_id,
                invocation_id=self.recorder.invocation_id,
            )
        else:
            assessment = _deterministic_auditor_assessment(authoritative_audit)
        report = AuditReport.from_output(
            assessment,
            authoritative_output=authoritative_audit,
        )
        event_type = EventType.LAYOUT_ACCEPTED if report.approved else EventType.LAYOUT_REJECTED
        self.recorder.emit(
            event_type,
            EventStatus.SUCCEEDED if report.approved else EventStatus.REJECTED,
            "Layout vollständig freigegeben"
            if report.approved
            else (f"Layout mit {len(report.violations)} echten Constraint-Verstößen abgelehnt"),
            agent_name="auditor",
            workflow_phase="audit",
            proposal_id=proposal.proposal_id,
            revision=proposal.revision,
            metadata={"violation_codes": [item.code for item in report.violations]},
        )
        for finding in report.violations:
            self.recorder.emit(
                EventType.AUDIT_WARNING,
                EventStatus.WARNING,
                f"{finding.tree_id}: {finding.rule_applied}",
                agent_name="auditor",
                workflow_phase="audit",
                proposal_id=proposal.proposal_id,
                revision=proposal.revision,
                metadata={
                    "code": finding.code,
                    "position": finding.position.model_dump() if finding.position else None,
                },
            )
        self._agent_completed("auditor", "Auditbericht erstellt", "audit", proposal)
        return report

    async def _revision(self, previous: PlannerProposal, audit: AuditReport) -> PlannerRevision:
        self._agent_started("urban_planner", "Beanstandete Positionen revidieren", "revision")
        assert audit.correction_request is not None
        if isinstance(self.provider, LiveDecisionProvider):
            rejected_ids = set(audit.correction_request.rejected_tree_ids)
            accepted_layout = [
                tree.model_dump(mode="json")
                for tree in previous.trees
                if tree.tree_id not in rejected_ids
            ]
            candidate_evidence = [
                candidate.model_dump(mode="json")
                for candidate in self.planner_ranked_candidates[:12]
            ]
            output = await self.provider.decide(
                AgentRole.URBAN_PLANNER,
                PlannerRevisionOutput,
                "Erzeuge ausschließlich PlannerRevisionOutput über set_model_response. "
                "Gib genau eine partielle Ersetzung je rejected_tree_id aus der "
                "CorrectionRequest zurück. correction_request_id und rejected_tree_id müssen "
                "exakt aus der CorrectionRequest stammen. Gib akzeptierte Bäume nicht erneut "
                "aus; sie werden von der Anwendung unverändert beibehalten. Wähle nur eine "
                "freie Position aus ranked_candidates, nie eine Position aus accepted_layout "
                "oder eine zuvor abgelehnte Position. Halte zwischen allen neuen Bäumen "
                f"mindestens {OptimizationConfig().min_new_tree_distance_m} m Abstand. "
                "Gib keine scenario_id, Requestwerte, Revision, Proposal-/Tree-/Kandidaten-IDs, "
                "Kosten, abgeleiteten Listen oder Workflowaktion aus. Der Auditor entscheidet "
                "anschließend über Annahme oder weitere Korrektur. Rufe keine Domain-Tools auf; "
                "CorrectionRequest, akzeptiertes Layout und Kandidaten sind vollständig "
                "bereitgestellt. Kein Markdown und kein Text außerhalb des JSON-Objekts. "
                f"correction={audit.correction_request.model_dump(mode='json')}; "
                f"accepted_layout={accepted_layout}; "
                f"ranked_candidates={candidate_evidence}",
                session_id=self.recorder.session_id,
                invocation_id=self.recorder.invocation_id,
            )
            revised_proposal = self._merge_planner_revision_output(
                output,
                previous=previous,
                correction=audit.correction_request,
            )
        else:
            revised_proposal = self.provider.proposal(guided=True, corrected=True)
        replaced = audit.correction_request.rejected_tree_ids
        retained = tuple(tree.tree_id for tree in previous.trees if tree.tree_id not in replaced)
        _verify_only_rejected_changed(previous, revised_proposal, set(replaced))
        revision = PlannerRevision(
            proposal=revised_proposal,
            correction_request_id=audit.correction_request.correction_request_id,
            replaced_tree_ids=replaced,
            retained_tree_ids=retained,
            decision_summary=(
                "Nur die durch den echten Auditbericht abgelehnten Positionen ersetzt."
            ),
        )
        self._validate_proposal_limits(revised_proposal)
        self._agent_completed(
            "urban_planner",
            f"Entwurf v{revised_proposal.revision + 1} erstellt",
            "revision",
            revised_proposal,
        )
        return revision

    async def _analyze(
        self,
        proposal: PlannerProposal,
        planner_audit: AuditReport,
    ) -> tuple[
        ClimateAnalysisReport,
        tuple[LayoutSelectionCandidate, ...],
        dict[str, Any],
    ]:
        self._status(
            AgentRunState.ANALYZING, "analysis", "Referenz und Agentenlayout werden bewertet"
        )
        self._agent_started("climate_analyst", "Freigegebenes Layout simulieren", "analysis")
        optimizer = await self.gateway.call(
            AgentRole.TECHNICAL_WORKFLOW,
            "optimize_tree_layout",
            {
                "scenario_id": self.request.scenario_id,
                "run_id": f"agent-ref-{uuid4().hex[:12]}",
                "backend": "jax",
                "seed": self.request.seed,
                "tree_count": self.request.tree_count,
                "budget_units": self.request.budget_units,
                "max_candidates": 60,
                "max_local_rounds": 12,
                "allowed_species": [item.value for item in self.request.allowed_species],
                "weights": self.request.objective_weights.model_dump(mode="json"),
            },
            phase="deterministic_reference",
        )
        optimized = _require_data(optimizer)
        simulation_metric_bundle(
            optimized["baseline_metrics"],
            tool_name="optimize_tree_layout",
            field_path="$.baseline_metrics",
            workflow_phase="deterministic_reference",
        )
        simulation_metric_bundle(
            optimized["example_metrics"],
            tool_name="optimize_tree_layout",
            field_path="$.example_metrics",
            workflow_phase="deterministic_reference",
        )
        optimized_metric_bundle = simulation_metric_bundle(
            optimized["optimized_metrics"],
            tool_name="optimize_tree_layout",
            field_path="$.optimized_metrics",
            workflow_phase="deterministic_reference",
        )
        optimizer_reference = self.gateway.records[-1].call_id
        optimized_trees = tuple(TreePlacement.model_validate(item) for item in optimized["layout"])
        optimized_audit_response = await self.gateway.call(
            AgentRole.AUDITOR,
            "validate_tree_layout",
            {
                "scenario_id": self.request.scenario_id,
                "trees": [tree.model_dump(mode="json") for tree in optimized_trees],
                "budget_units": self.request.budget_units,
                "tree_count": self.request.tree_count,
            },
            phase="optimized_layout_audit",
        )
        optimized_audit = _require_data(optimized_audit_response)
        optimized_audit_reference = self.gateway.records[-1].call_id
        analyst_responses = await self.gateway.call_many(
            AgentRole.CLIMATE_ANALYST,
            [
                (
                    "simulate_temperature",
                    {
                        "scenario_id": self.request.scenario_id,
                        "trees": [
                            tree.to_placement().model_dump(mode="json") for tree in proposal.trees
                        ],
                        "backend": "jax",
                        "seed": self.request.seed,
                    },
                ),
                (
                    "evaluate_tree_layout",
                    {
                        "scenario_id": self.request.scenario_id,
                        "trees": [
                            tree.to_placement().model_dump(mode="json") for tree in proposal.trees
                        ],
                        "backend": "jax",
                        "seed": self.request.seed,
                        "budget_units": self.request.budget_units,
                        "weights": self.request.objective_weights.model_dump(mode="json"),
                    },
                ),
                (
                    "compare_scenarios",
                    {
                        "scenario_id": self.request.scenario_id,
                        "trees": [
                            tree.to_placement().model_dump(mode="json") for tree in proposal.trees
                        ],
                        "backend": "jax",
                        "seed": self.request.seed,
                    },
                ),
            ],
            phase="analysis",
        )
        simulated, evaluated, compared = (_require_data(item) for item in analyst_responses)
        simulation_reference, evaluation_reference, comparison_reference = (
            item.call_id for item in self.gateway.records[-3:]
        )
        if not evaluated.get("valid"):
            raise RuntimeError("FINAL_LAYOUT_INVALID: evaluation rejected audited layout")
        planner_metric_bundle = simulation_metric_bundle(
            simulated["metrics"],
            tool_name="simulate_temperature",
            field_path="$.metrics",
            workflow_phase="analysis",
        )
        simulation_metric_bundle(
            evaluated["metrics"],
            tool_name="evaluate_tree_layout",
            field_path="$.metrics",
            workflow_phase="analysis",
        )
        if isinstance(self.provider, LiveDecisionProvider):
            try:
                assessment = await self.provider.decide(
                    AgentRole.CLIMATE_ANALYST,
                    ClimateAssessmentOutput,
                    "Erzeuge ausschließlich ClimateAssessmentOutput über set_model_response. "
                    "Interpretiere die vollständig bereitgestellte autoritative Evidenz. "
                    "Berechne keine Scores oder Differenzen neu und gib keine Messwerte, "
                    "Zahlen, Einheiten, IDs oder Toolreferenzen zurück. Rufe keine Domain-Tools "
                    "auf; alle erforderlichen Messwerte liegen bereits vor. Gib nur "
                    "assessment_summary, trade_offs, recommendation, evidence_summary und "
                    "assumptions aus. Kein Markdown und kein Text außerhalb des JSON-Objekts. "
                    "authoritative_context="
                    f"{_climate_assessment_context(optimized, simulated, evaluated, compared)}",
                    session_id=self.recorder.session_id,
                    invocation_id=self.recorder.invocation_id,
                )
            except InvalidAgentOutputError as error:
                mismatch = _legacy_analyst_score_mismatch(error, evaluated)
                if mismatch is not None:
                    raise AnalystMetricMismatchError(mismatch) from error
                raise
        else:
            assessment = _deterministic_climate_assessment()
        analysis = ClimateAnalysisReport.from_output(
            assessment,
            scenario_id=self.request.scenario_id,
            proposal_id=proposal.proposal_id,
            optimizer_result=optimized,
            simulation_result=simulated,
            evaluation_result=evaluated,
            comparison_result=compared,
        )
        planner_candidate = LayoutSelectionCandidate(
            layout_id=proposal.proposal_id,
            source="planner",
            trees=proposal.placements(),
            cost_units=proposal.expected_total_cost,
            audit_approved=planner_audit.approved,
            audit_tool_reference=planner_audit.tool_result_reference,
            objective_score=float(evaluated["objective"]["total_score"]),
            raw_metrics=planner_metric_bundle.numeric_metrics,
            metric_metadata=planner_metric_bundle.metadata,
            metric_comparisons=analysis.metrics,
            data_sources=(
                planner_audit.tool_result_reference,
                simulation_reference,
                evaluation_reference,
                comparison_reference,
            ),
        )
        optimized_candidate = await self._optimized_layout_candidate(
            optimized=optimized,
            optimized_trees=optimized_trees,
            audit=optimized_audit,
            metric_bundle=optimized_metric_bundle,
            optimizer_reference=optimizer_reference,
            audit_reference=optimized_audit_reference,
        )
        self._agent_completed("climate_analyst", "Vergleichsbericht erstellt", "analysis", proposal)
        comparison = {
            "baseline_metrics": optimized["baseline_metrics"],
            "example_metrics": optimized["example_metrics"],
            "example_score": optimized["example_score"],
            "optimized_layout": optimized["layout"],
            "optimized_metrics": optimized["optimized_metrics"],
            "optimized_score": optimized["score"],
            "optimized_layout_id": optimized_candidate.layout_id,
            "optimized_audit_approved": optimized_candidate.audit_approved,
            "optimized_audit_tool_reference": optimized_candidate.audit_tool_reference,
            "agent_comparison": compared,
        }
        return analysis, (planner_candidate, optimized_candidate), comparison

    async def _optimized_layout_candidate(
        self,
        *,
        optimized: dict[str, Any],
        optimized_trees: tuple[TreePlacement, ...],
        audit: dict[str, Any],
        metric_bundle: SimulationMetricBundle,
        optimizer_reference: str,
        audit_reference: str,
    ) -> LayoutSelectionCandidate:
        """Build one optimizer candidate only from deterministic tool evidence."""
        layout_id = str(optimized["run_id"])
        if not audit.get("valid"):
            return LayoutSelectionCandidate(
                layout_id=layout_id,
                source="optimizer",
                trees=optimized_trees,
                cost_units=float(optimized["cost_units"]),
                audit_approved=False,
                audit_tool_reference=audit_reference,
                data_sources=(optimizer_reference, audit_reference),
            )
        comparison_response = await self.gateway.call(
            AgentRole.CLIMATE_ANALYST,
            "compare_scenarios",
            {
                "scenario_id": self.request.scenario_id,
                "trees": [tree.model_dump(mode="json") for tree in optimized_trees],
                "backend": "jax",
                "seed": self.request.seed,
            },
            phase="optimized_layout_comparison",
        )
        compared = _require_data(comparison_response)
        comparison_reference = self.gateway.records[-1].call_id
        metrics = _metric_comparisons_from_tools(
            baseline=optimized["baseline_metrics"],
            layout=optimized["optimized_metrics"],
            compared=compared,
            baseline_reference=optimizer_reference,
            layout_reference=optimizer_reference,
            comparison_reference=comparison_reference,
        )
        return LayoutSelectionCandidate(
            layout_id=layout_id,
            source="optimizer",
            trees=optimized_trees,
            cost_units=float(optimized["cost_units"]),
            audit_approved=True,
            audit_tool_reference=audit_reference,
            objective_score=float(optimized["score"]),
            raw_metrics=metric_bundle.numeric_metrics,
            metric_metadata=metric_bundle.metadata,
            metric_comparisons=metrics,
            data_sources=(
                optimizer_reference,
                audit_reference,
                comparison_reference,
            ),
        )

    async def _final_decision(
        self,
        proposal: PlannerProposal,
        analysis: ClimateAnalysisReport,
        selected_layout: LayoutSelectionCandidate,
    ) -> CoordinatorFinalDecision:
        self._agent_started("coordinator", "Finale Empfehlung erstellen", "final_decision")
        assessment = _deterministic_final_assessment(analysis)
        decision = CoordinatorFinalDecision.from_output(
            assessment,
            selected_layout=selected_layout,
        )
        if (
            decision.selected_layout_id != selected_layout.layout_id
            or not selected_layout.audit_approved
            or not decision.approved
        ):
            raise RuntimeError("INVALID_AGENT_OUTPUT: coordinator selected unaudited layout")
        if isinstance(self.provider, LiveDecisionProvider):
            await self.provider.trace_deterministic_final(
                decision,
                session_id=self.recorder.session_id,
                invocation_id=self.recorder.invocation_id,
            )
        self.recorder.emit(
            EventType.FINAL_DECISION_CREATED,
            EventStatus.SUCCEEDED,
            decision.decision_summary,
            agent_name="coordinator",
            workflow_phase="final_decision",
            proposal_id=proposal.proposal_id,
            revision=proposal.revision,
            metadata={
                "selected_layout_id": selected_layout.layout_id,
                "selected_layout_source": selected_layout.source,
                "audit_tool_reference": selected_layout.audit_tool_reference,
            },
        )
        self._agent_completed(
            "coordinator", "Finale Entscheidung erstellt", "final_decision", proposal
        )
        return decision

    async def _record_adk_event(self, event: AdkEvent) -> None:
        append_jsonl(self.output / "adk_events.jsonl", redacted_adk_event(event))
        mapped = map_adk_event(
            event,
            run_id=self.recorder.run_id,
            sequence_no=len(self.recorder.events),
            provider=self.recorder.provider.value,
            session_id=self.recorder.session_id,
            workflow_phase="live_llm",
        )
        self.recorder.append_mapped(mapped)

    def _agent_started(self, name: str, summary: str, phase: str) -> None:
        self.agent_calls += 1
        self.recorder.emit(
            EventType.AGENT_STARTED,
            EventStatus.STARTED,
            summary,
            agent_name=name,
            workflow_phase=phase,
        )

    def _agent_completed(
        self,
        name: str,
        summary: str,
        phase: str,
        proposal: PlannerProposal | None = None,
    ) -> None:
        self.recorder.emit(
            EventType.STRUCTURED_OUTPUT_VALIDATED,
            EventStatus.SUCCEEDED,
            "Strukturierte Agentenausgabe Pydantic-validiert",
            agent_name=name,
            workflow_phase=phase,
            proposal_id=proposal.proposal_id if proposal else None,
            revision=proposal.revision if proposal else None,
        )
        self.recorder.emit(
            EventType.AGENT_COMPLETED,
            EventStatus.SUCCEEDED,
            summary,
            agent_name=name,
            workflow_phase=phase,
            proposal_id=proposal.proposal_id if proposal else None,
            revision=proposal.revision if proposal else None,
        )

    def _handoff(
        self,
        source: str,
        target: str,
        summary: str,
        *,
        proposal: PlannerProposal | None = None,
    ) -> None:
        item = new_handoff(
            self.recorder.run_id,
            source,
            target,
            summary,
            proposal_id=proposal.proposal_id if proposal else None,
            revision=proposal.revision if proposal else None,
        )
        self.handoffs.append(item)
        append_jsonl(self.output / "handoffs.jsonl", item)
        self.recorder.emit(
            EventType.HANDOFF_CREATED,
            EventStatus.SUCCEEDED,
            f"{source} -> {target}: {summary}",
            agent_name=source,
            workflow_phase="handoff",
            proposal_id=item.proposal_id,
            revision=item.revision,
            metadata={"target_agent": target, "handoff_id": item.handoff_id},
        )

    def _validate_proposal_limits(self, proposal: PlannerProposal) -> None:
        if self.loaded_scenario_id is None:
            raise RuntimeError("WORKFLOW_STATE_INVALID: scenario was not loaded")
        if proposal.scenario_id != self.loaded_scenario_id:
            raise RuntimeError("INVALID_AGENT_OUTPUT: scenario mismatch")
        if len(proposal.trees) != self.request.tree_count:
            raise RuntimeError("INVALID_AGENT_OUTPUT: wrong tree count")
        if proposal.expected_total_cost > self.request.budget_units:
            raise RuntimeError("INVALID_AGENT_OUTPUT: proposal exceeds budget")
        if any(tree.species not in self.request.allowed_species for tree in proposal.trees):
            raise RuntimeError("INVALID_AGENT_OUTPUT: disallowed tree species")

    def _complete_planner_output(
        self,
        output: PlannerProposalOutput,
        *,
        revision_number: int,
        previous: PlannerProposal | None = None,
    ) -> PlannerProposal:
        """Shared CLI/ADK-Web transition from model choices to the domain proposal."""
        if self.loaded_scenario_id is None:
            raise RuntimeError("WORKFLOW_STATE_INVALID: scenario was not loaded")
        proposal_id = f"planner-{uuid4().hex[:12]}"
        tree_costs = OptimizationConfig().tree_costs
        completion = complete_planner_output(
            output,
            original_request=self.request,
            ranked_candidates=self.planner_ranked_candidates,
            tree_costs=tree_costs,
            proposal_id=proposal_id,
            revision_number=revision_number,
        )
        tree_ids = _tree_ids_for_completed_output(completion.output, previous)
        proposal = PlannerProposal.from_output(
            completion.output,
            original_request=self.request,
            loaded_scenario_id=self.loaded_scenario_id,
            revision_number=revision_number,
            proposal_id=proposal_id,
            candidate_ids_by_position=self.planner_candidate_ids_by_position,
            tree_costs=tree_costs,
            tree_ids=tree_ids,
        )
        append_jsonl(self.output / "planner_completion.jsonl", completion.record)
        self.recorder.emit(
            EventType.DECISION_RECORDED,
            EventStatus.WARNING if completion.record.changed else EventStatus.SUCCEEDED,
            (
                "Planner-Auswahl deterministisch auf "
                f"{completion.record.final_tree_count} Bäume vervollständigt"
            ),
            agent_name="urban_planner",
            workflow_phase="planner_completion",
            proposal_id=proposal.proposal_id,
            revision=proposal.revision,
            metadata=completion.record.model_dump(mode="json"),
        )
        return proposal

    def _merge_planner_revision_output(
        self,
        output: PlannerRevisionOutput,
        *,
        previous: PlannerProposal,
        correction: CorrectionRequest,
    ) -> PlannerProposal:
        """Shared CLI/ADK-Web merge from a partial revision into a complete proposal."""
        if self.loaded_scenario_id is None or self.loaded_cell_size_m is None:
            raise RuntimeError("WORKFLOW_STATE_INVALID: scenario metadata was not loaded")
        proposal_id = f"planner-{uuid4().hex[:12]}"
        config = OptimizationConfig()
        try:
            merged = merge_planner_revision(
                output,
                previous=previous,
                correction=correction,
                original_request=self.request,
                ranked_candidates=self.planner_ranked_candidates,
                tree_costs=config.tree_costs,
                cell_size_m=self.loaded_cell_size_m,
                minimum_new_tree_distance_m=config.min_new_tree_distance_m,
                revised_proposal_id=proposal_id,
            )
        except InfeasibleRevisionError as exc:
            append_jsonl(self.output / "planner_revision_merge.jsonl", exc.record)
            self.recorder.emit(
                EventType.DECISION_RECORDED,
                EventStatus.FAILED,
                "Planner-Revision kann mit echten Kandidaten nicht vervollständigt werden",
                agent_name="urban_planner",
                workflow_phase="revision_merge",
                proposal_id=proposal_id,
                revision=previous.revision + 1,
                metadata=exc.record.model_dump(mode="json"),
                error={
                    "code": "INFEASIBLE_REVISION",
                    "message": str(exc),
                    "retryable": False,
                },
            )
            raise
        proposal = PlannerProposal.from_output(
            merged.output,
            original_request=self.request,
            loaded_scenario_id=self.loaded_scenario_id,
            revision_number=previous.revision + 1,
            proposal_id=proposal_id,
            candidate_ids_by_position=self.planner_candidate_ids_by_position,
            tree_costs=config.tree_costs,
            tree_ids=merged.tree_ids,
        )
        append_jsonl(self.output / "planner_revision_merge.jsonl", merged.record)
        fallback_used = any(
            item.source == "ranked_fallback" for item in merged.record.selected_replacements
        )
        self.recorder.emit(
            EventType.DECISION_RECORDED,
            (
                EventStatus.WARNING
                if merged.record.discarded_replacements or fallback_used
                else EventStatus.SUCCEEDED
            ),
            (
                "Partielle Planner-Revision in ein vollständiges Layout mit "
                f"{merged.record.final_tree_count} Bäumen überführt"
            ),
            agent_name="urban_planner",
            workflow_phase="revision_merge",
            proposal_id=proposal.proposal_id,
            revision=proposal.revision,
            metadata=merged.record.model_dump(mode="json"),
        )
        return proposal

    def _status(self, state: AgentRunState, phase: str, message: str) -> None:
        if self.status_callback is None:
            return
        llm_calls = (
            self.provider.llm_call_count if isinstance(self.provider, LiveDecisionProvider) else 0
        )
        self.status_callback(
            state,
            phase,
            message,
            llm_calls,
            len(self.gateway.records),
            sum(
                1
                for event in self.recorder.events
                if event.event_type is EventType.CORRECTION_ROUND_STARTED
            ),
        )

    def _check_cancelled(self) -> None:
        if self.cancellation_file is not None and self.cancellation_file.is_file():
            raise RuntimeError("WORKFLOW_CANCELLED: cancellation requested")


class UrbanGreenAgentWorkflow(BaseAgent):
    """Custom ADK workflow agent delegating to the deterministic controller."""

    _service: AgentWorkflowService = PrivateAttr()
    _result: WorkflowResult | None = PrivateAttr(default=None)

    def __init__(self, service: AgentWorkflowService) -> None:
        super().__init__(
            name="urban_green_agent_workflow",
            description="Technical orchestration; not an additional subject-matter LLM agent.",
            sub_agents=[],
            timeout=service.settings.agent_workflow_timeout_seconds,
        )
        self._service = service

    @property
    def result(self) -> WorkflowResult | None:
        return self._result

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[AdkEvent, None]:
        self._result = await self._service.execute()
        yield AdkEvent(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(text="Controlled agent workflow completed; see validated artifacts.")
                ],
            ),
            output={"status": "completed", "run_id": self._service.recorder.run_id},
        )


def _require_data(response: ToolResponse) -> dict[str, Any]:
    if not response.ok or response.data is None:
        code = response.error.code if response.error else "TOOL_FAILED"
        raise RuntimeError(f"{code}: required MCP tool failed")
    return dict(response.data)


def _auditor_output_from_tool(
    proposal: PlannerProposal, data: dict[str, Any], tool_reference: str
) -> AuditorOutput:
    violations = data.get("violations", [])
    findings = tuple(
        AuditFinding(
            code=item["code"],
            tree_id=item.get("tree_id"),
            position=item.get("position"),
            rule_applied=item["description_de"],
            measured_result=(
                f"Messwert={item.get('measured_value')}; Grenze={item.get('allowed_limit')} "
                f"{item.get('unit') or ''}"
            ),
            correction=item["correction_de"],
        )
        for item in violations
    )
    rejected_ids = tuple(sorted({item.tree_id for item in findings if item.tree_id}))
    rejected_positions = tuple(
        tree.position for tree in proposal.trees if tree.tree_id in rejected_ids
    )
    accepted_positions = tuple(
        tree.position for tree in proposal.trees if tree.tree_id not in rejected_ids
    )
    approved = bool(data["valid"])
    correction = None
    if not approved:
        correction = CorrectionRequest(
            correction_request_id=f"CR-{proposal.revision + 1:03d}",
            proposal_id=proposal.proposal_id,
            rejected_tree_ids=rejected_ids,
            violation_codes=tuple(sorted({item.code for item in findings})),
            instruction=(
                "Nur abgelehnte Positionen ersetzen und alle harten Regeln erneut prüfen lassen."
            ),
        )
    return AuditorOutput(
        proposal_id=proposal.proposal_id,
        approved=approved,
        tool_result_reference=tool_reference,
        violations=findings,
        accepted_positions=accepted_positions,
        rejected_positions=rejected_positions,
        correction_request=correction,
        next_action=("climate_analysis" if approved else "revise_rejected_positions"),
    )


def _auditor_assessment_context(audit: AuditorOutput) -> dict[str, object]:
    """Return bounded evidence without asking the LLM to reproduce control data."""
    return {
        "validation_status": "valid" if audit.approved else "violations_present",
        "violation_count": len(audit.violations),
        "findings": [
            {
                "rule_applied": finding.rule_applied,
                "measured_result": finding.measured_result,
                "correction": finding.correction,
            }
            for finding in audit.violations
        ],
    }


def _deterministic_auditor_assessment(
    audit: AuditorOutput,
) -> AuditorAssessmentOutput:
    """Create the offline narrative while keeping all control data authoritative."""
    if audit.approved:
        return AuditorAssessmentOutput(
            assessment_summary="Alle deterministisch geprüften harten Regeln sind erfüllt.",
            evidence_summary="Das aktuelle validate_tree_layout-Ergebnis enthält keine Verstöße.",
            assumptions=("Synthetische Demonstration; keine reale Planungsfreigabe.",),
        )
    return AuditorAssessmentOutput(
        assessment_summary=(
            f"Das Layout verletzt {len(audit.violations)} deterministisch geprüfte harte Regeln."
        ),
        evidence_summary=(
            "Die Ablehnung und Korrekturanforderung beruhen ausschließlich auf "
            "validate_tree_layout."
        ),
        assumptions=("Synthetische Demonstration; keine reale Planungsfreigabe.",),
    )


def _verify_only_rejected_changed(
    previous: PlannerProposal, revised: PlannerProposal, rejected_ids: set[str]
) -> None:
    old = {tree.tree_id: tree for tree in previous.trees}
    new = {tree.tree_id: tree for tree in revised.trees}
    if old.keys() != new.keys() or revised.revision != previous.revision + 1:
        raise RuntimeError("INVALID_REVISION: tree ids or revision sequence changed")
    for tree_id in old.keys() - rejected_ids:
        if (
            old[tree_id].position != new[tree_id].position
            or old[tree_id].species != new[tree_id].species
        ):
            raise RuntimeError("INVALID_REVISION: unchallenged position changed")
    if any(old[tree_id].position == new[tree_id].position for tree_id in rejected_ids):
        raise RuntimeError("INVALID_REVISION: rejected position was not replaced")


def _select_best_audited_layout(
    candidates: tuple[LayoutSelectionCandidate, ...],
) -> LayoutSelectionCandidate:
    """Select the highest existing objective score among approved layouts only."""
    approved = tuple(
        candidate
        for candidate in candidates
        if candidate.audit_approved and candidate.objective_score is not None
    )
    if not approved:
        raise RuntimeError("NO_AUDITED_LAYOUT: no approved layout is available")
    return max(
        approved,
        key=lambda candidate: (
            candidate.objective_score,
            candidate.source == "planner",
        ),
    )


def _metric_comparisons_from_tools(
    *,
    baseline: dict[str, Any],
    layout: dict[str, Any],
    compared: dict[str, Any],
    baseline_reference: str,
    layout_reference: str,
    comparison_reference: str,
) -> tuple[MetricComparison, ...]:
    """Copy final metrics and differences from authoritative tool results."""
    metric_sources = (
        (
            "mean_surface_temperature_12_18",
            "mean_surface_temperature_12_18_c",
            "mean_temperature_k",
            "K",
        ),
        (
            "surface_temperature_p95",
            "surface_temperature_p95_c",
            "p95_temperature_k",
            "K",
        ),
        (
            "maximum_hot_area",
            "maximum_hot_area_m2",
            "hot_area_m2",
            "m²",
        ),
        (
            "important_path_mean_temperature",
            "important_path_mean_surface_temperature_12_18_c",
            "path_temperature_k",
            "K",
        ),
    )
    return tuple(
        MetricComparison(
            metric_name=metric_name,
            baseline_value=float(baseline[value_key]),
            layout_value=float(layout[value_key]),
            difference=float(compared[difference_key]),
            unit=unit,
            evidence_reference=(
                f"{baseline_reference}:baseline_metrics.{value_key}|"
                f"{layout_reference}:layout_metrics.{value_key}|"
                f"{comparison_reference}:{difference_key}"
            ),
        )
        for metric_name, value_key, difference_key, unit in metric_sources
    )


def _deterministic_final_assessment(
    analysis: ClimateAnalysisReport,
) -> CoordinatorFinalAssessmentOutput:
    """Build the final narrative exclusively from validated analyst evidence."""
    trade_offs = tuple(dict.fromkeys(item.assessment for item in analysis.trade_offs))
    limitations = tuple(
        dict.fromkeys(
            (
                *analysis.assumptions,
                "Synthetisches Raster und vereinfachte Oberflächenenergiebilanz.",
                "Keine reale stadtklimatische oder bauliche Planungsaussage.",
            )
        )
    )
    return CoordinatorFinalAssessmentOutput(
        decision_summary=(
            "Das beste erfolgreich auditierte Layout wird für die synthetische "
            "Demonstration freigegeben."
        ),
        accepted_trade_offs=trade_offs,
        unresolved_limitations=limitations,
        recommendation_summary=analysis.recommendation,
    )


def _climate_assessment_context(
    optimized: dict[str, Any],
    simulated: dict[str, Any],
    evaluated: dict[str, Any],
    compared: dict[str, Any],
) -> dict[str, object]:
    """Bound authoritative values for interpretation without exposing large arrays."""
    metric_keys = (
        "mean_surface_temperature_12_18_c",
        "surface_temperature_p95_c",
        "maximum_hot_area_m2",
        "important_path_mean_surface_temperature_12_18_c",
        "important_path_shade_fraction_12_18",
        "daily_max_temperature_c",
    )
    simulation_metrics = simulated["metrics"]
    return {
        "layout_score": evaluated["objective"]["total_score"],
        "layout_metrics": {key: simulation_metrics[key] for key in metric_keys},
        "comparison": compared,
        "reference_example_score": optimized["example_score"],
        "reference_optimized_score": optimized["score"],
        "interpretation_rule": (
            "Describe direction, trade-offs and limitations without repeating numbers."
        ),
    }


def _legacy_analyst_score_mismatch(
    error: InvalidAgentOutputError,
    evaluated: dict[str, Any],
) -> AnalystMetricMismatchDiagnostic | None:
    """Classify only the known legacy layout_score field, never arbitrary output."""
    field_path = "$.layout_score"
    attempts = (
        error.diagnostic.repair_validation_error,
        error.diagnostic.initial_validation_error,
    )
    model_summary = error.diagnostic.invalid_value_summaries.get(field_path)
    for attempt in attempts:
        if model_summary is None and attempt is not None:
            model_summary = attempt.invalid_value_summaries.get(field_path)
    if model_summary is None:
        return None
    try:
        model_value = json.loads(model_summary)
    except json.JSONDecodeError:
        model_value = model_summary
    objective = evaluated.get("objective")
    if not isinstance(objective, dict) or "total_score" not in objective:
        return None
    return AnalystMetricMismatchDiagnostic(
        field="layout_score",
        tool_value=objective["total_score"],
        model_value=model_value,
        tool_source="evaluate_tree_layout:objective.total_score",
    )


def _deterministic_climate_assessment() -> ClimateAssessmentOutput:
    """Provide demo-only narrative while all measurements still come from real tools."""
    return ClimateAssessmentOutput(
        assessment_summary=(
            "Das auditierte Layout zeigt eine nachvollziehbare thermische Wirkung innerhalb "
            "der Grenzen der synthetischen Demonstration."
        ),
        trade_offs=(
            ClimateTradeOffOutput(
                topic="Robuste Wirkung und Einzelmaximum",
                assessment=(
                    "Flächenbezogene Kennzahlen beschreiben die räumliche Wirkung; ein "
                    "unverändertes globales Maximum kann auf einer nicht erreichten "
                    "Einzelzelle bleiben."
                ),
            ),
            ClimateTradeOffOutput(
                topic="Agentenlayout und deterministische Referenz",
                assessment=(
                    "Der begrenzte Optimierer bleibt eine getrennte Vergleichsreferenz und "
                    "ersetzt das Agentenlayout nicht."
                ),
            ),
        ),
        recommendation=(
            "Das auditierte Layout ist als synthetische Demonstrationsvariante "
            "nachvollziehbar vergleichbar."
        ),
        evidence_summary=(
            "Die Bewertung stützt sich auf deterministische Simulation, Validierung und "
            "Vergleichsauswertung."
        ),
        assumptions=("Keine reale stadtklimatische oder bauliche Planung.",),
    )


def _planner_output_from_proposal(proposal: PlannerProposal) -> PlannerProposalOutput:
    """Project an internal proposal back to model-owned planner choices only."""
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
    )


def _candidate_ids_by_position(
    evidence: list[dict[str, Any]],
) -> dict[tuple[int, int], str]:
    """Index only candidate identifiers returned by the actual MCP result."""
    return {
        (candidate.position.row, candidate.position.col): candidate.candidate_id
        for candidate in _ranked_candidates(evidence)
    }


def _ranked_candidates(evidence: list[dict[str, Any]]) -> tuple[CandidateCell, ...]:
    """Retain the exact validated ranking returned by propose_candidate_cells."""
    result: list[CandidateCell] = []
    seen_cells: dict[tuple[int, int], str] = {}
    seen_ids: set[str] = set()
    for item in evidence:
        raw_candidates = item.get("candidates")
        if not isinstance(raw_candidates, list):
            continue
        for raw_candidate in raw_candidates:
            candidate = CandidateCell.model_validate(raw_candidate)
            cell = (candidate.position.row, candidate.position.col)
            if cell in seen_cells:
                raise RuntimeError("INVALID_TOOL_OUTPUT: duplicate candidate position")
            if candidate.candidate_id in seen_ids:
                raise RuntimeError("INVALID_TOOL_OUTPUT: duplicate candidate id")
            seen_cells[cell] = candidate.candidate_id
            seen_ids.add(candidate.candidate_id)
            result.append(candidate)
    return tuple(result)


def _tree_ids_for_completed_output(
    output: PlannerProposalOutput,
    previous: PlannerProposal | None,
) -> tuple[str, ...] | None:
    """Preserve revision tree identities by retained position."""
    if previous is None:
        return None
    previous_by_cell = {
        (tree.position.row, tree.position.col): tree.tree_id for tree in previous.trees
    }
    final_cells = {(tree.position.row, tree.position.col) for tree in output.trees}
    available_ids = [
        tree.tree_id
        for tree in previous.trees
        if (tree.position.row, tree.position.col) not in final_cells
    ]
    assigned: list[str] = []
    for tree in output.trees:
        cell = (tree.position.row, tree.position.col)
        retained_id = previous_by_cell.get(cell)
        if retained_id is not None:
            assigned.append(retained_id)
            continue
        if not available_ids:
            raise RuntimeError("INVALID_REVISION: no tree id available for replacement")
        assigned.append(available_ids.pop(0))
    return tuple(assigned)


def _trim_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in evidence:
        copy = dict(item)
        if isinstance(copy.get("candidates"), list):
            copy["candidates"] = copy["candidates"][:12]
        if isinstance(copy.get("heat_islands"), list):
            copy["heat_islands"] = copy["heat_islands"][:6]
        result.append(copy)
    return result
