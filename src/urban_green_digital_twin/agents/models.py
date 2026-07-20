"""Strict, presentation-safe contracts for the agent workflow."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition, TimeStepMetrics, TreePlacement
from urban_green_digital_twin.optimization.models import ObjectiveWeights

AGENT_SCHEMA_VERSION = "1.0.0"


class AgentModel(BaseModel):
    """Immutable boundary model rejecting extras and non-finite numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AgentProvider(StrEnum):
    LIVE_GEMINI = "live_gemini"
    SCRIPTED_DEMO = "scripted_demo"


class WorkflowVariant(StrEnum):
    GUIDED = "guided"
    FREE = "free"


class AgentRunState(StrEnum):
    PENDING = "pending"
    STARTING = "starting"
    RUNNING = "running"
    WAITING_FOR_MODEL = "waiting_for_model"
    WAITING_FOR_TOOL = "waiting_for_tool"
    REVISING = "revising"
    ANALYZING = "analyzing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class NormalizedPlanningRequest(AgentModel):
    schema_version: str = AGENT_SCHEMA_VERSION
    scenario_id: str = Field(min_length=1, max_length=100)
    user_request: str = Field(min_length=1, max_length=2000)
    tree_count: int = Field(gt=0, le=30)
    budget_units: float = Field(gt=0)
    objective_weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies)
    workflow: WorkflowVariant = WorkflowVariant.GUIDED
    max_revisions: int = Field(default=2, ge=0, le=2)
    seed: int = 42
    assumptions: tuple[str, ...] = ()

    @field_validator("allowed_species")
    @classmethod
    def unique_species(cls, value: tuple[TreeSpecies, ...]) -> tuple[TreeSpecies, ...]:
        if not value or len(value) != len(set(value)):
            raise ValueError("allowed_species must contain unique values")
        return value


class CoordinatorPlanOutput(AgentModel):
    """JSON-native Coordinator decisions without application-owned request fields."""

    request_id: str = Field(min_length=1)
    workflow_steps: tuple[str, ...]
    decision_summary: str = Field(min_length=1, max_length=1000)
    next_requested_action: Literal["load_baseline_and_plan"] = Field(
        default="load_baseline_and_plan",
        description=(
            "Exact workflow control value. Must always be "
            "'load_baseline_and_plan'. Do not use tool names such as "
            "'LOAD_SCENARIO'."
        ),
    )

    @field_validator("next_requested_action", mode="before")
    @classmethod
    def normalize_next_requested_action(cls, value: object) -> object:
        """Normalize only the three known legacy workflow aliases."""
        aliases = {
            "LOAD_SCENARIO": "load_baseline_and_plan",
            "load_scenario": "load_baseline_and_plan",
            "LOAD_BASELINE_AND_PLAN": "load_baseline_and_plan",
        }
        return aliases.get(value, value) if isinstance(value, str) else value


class CoordinatorPlan(CoordinatorPlanOutput):
    """Complete internal plan after deterministic application enrichment."""

    normalized_request: NormalizedPlanningRequest

    @classmethod
    def from_output(
        cls,
        output: CoordinatorPlanOutput,
        *,
        original_request: NormalizedPlanningRequest,
    ) -> Self:
        """Attach the complete authoritative request without model substitutions."""
        return cls.model_validate(
            {
                **output.model_dump(mode="python"),
                "normalized_request": original_request,
            }
        )


class PlannerTreeOutput(AgentModel):
    """One fachliche tree choice made by the Planner LLM."""

    position: GridPosition
    species: TreeSpecies
    evidence_summary: str = Field(min_length=1, max_length=500)


class PlannerProposalOutput(AgentModel):
    """Planner-owned choices without application- or tool-owned control fields."""

    trees: tuple[PlannerTreeOutput, ...] = Field(min_length=1, max_length=30)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = ()


class ProposedTree(AgentModel):
    tree_id: str = Field(min_length=1, max_length=100)
    position: GridPosition
    species: TreeSpecies
    expected_cost_units: float = Field(gt=0)
    source_candidate_id: str | None = Field(default=None, max_length=100)
    evidence_summary: str = Field(min_length=1, max_length=500)

    def to_placement(self) -> TreePlacement:
        return TreePlacement(tree_id=self.tree_id, position=self.position, species=self.species)


class PlannerProposal(AgentModel):
    """Complete internal proposal enriched from authoritative application state."""

    proposal_id: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=0, le=2)
    scenario_id: str = Field(min_length=1)
    positions: tuple[GridPosition, ...]
    tree_species: tuple[TreeSpecies, ...]
    trees: tuple[ProposedTree, ...]
    expected_total_cost: float = Field(gt=0)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    source_candidate_ids: tuple[str, ...]
    assumptions: tuple[str, ...] = ()
    next_requested_action: Literal["audit"] = "audit"

    @classmethod
    def from_output(
        cls,
        output: PlannerProposalOutput,
        *,
        original_request: NormalizedPlanningRequest,
        loaded_scenario_id: str,
        revision_number: int,
        proposal_id: str,
        candidate_ids_by_position: Mapping[tuple[int, int], str],
        tree_costs: Mapping[TreeSpecies, float],
        tree_ids: tuple[str, ...] | None = None,
    ) -> Self:
        """Enrich Planner choices without allowing model-owned fixed values."""
        if len(output.trees) != original_request.tree_count:
            raise ValueError("planner output tree count does not match the authoritative request")
        if not loaded_scenario_id:
            raise ValueError("loaded scenario id is required")
        assigned_tree_ids = tree_ids or tuple(
            f"planned-{index:02d}" for index in range(1, len(output.trees) + 1)
        )
        if len(assigned_tree_ids) != len(output.trees):
            raise ValueError("application tree ids must match planner tree count")

        trees: list[ProposedTree] = []
        for tree_id, choice in zip(assigned_tree_ids, output.trees, strict=True):
            if choice.species not in original_request.allowed_species:
                raise ValueError("planner output contains a disallowed tree species")
            cost = tree_costs.get(choice.species)
            if cost is None or cost <= 0:
                raise ValueError("authoritative tree cost is missing or invalid")
            cell = (choice.position.row, choice.position.col)
            candidate_id = candidate_ids_by_position.get(cell)
            if candidate_id is None:
                raise ValueError("planner output position has no authoritative candidate id")
            trees.append(
                ProposedTree(
                    tree_id=tree_id,
                    position=choice.position,
                    species=choice.species,
                    expected_cost_units=cost,
                    source_candidate_id=candidate_id,
                    evidence_summary=choice.evidence_summary,
                )
            )

        completed_trees = tuple(trees)
        expected_total_cost = sum(tree.expected_cost_units for tree in completed_trees)
        if expected_total_cost > original_request.budget_units:
            raise ValueError("planner output exceeds the authoritative budget")
        return cls(
            proposal_id=proposal_id,
            revision=revision_number,
            scenario_id=loaded_scenario_id,
            positions=tuple(tree.position for tree in completed_trees),
            tree_species=tuple(tree.species for tree in completed_trees),
            trees=completed_trees,
            expected_total_cost=expected_total_cost,
            evidence_summary=output.evidence_summary,
            source_candidate_ids=tuple(
                tree.source_candidate_id
                for tree in completed_trees
                if tree.source_candidate_id is not None
            ),
            assumptions=output.assumptions,
            next_requested_action="audit",
        )

    @model_validator(mode="after")
    def consistent_tree_lists(self) -> Self:
        if not self.trees:
            raise ValueError("proposal requires at least one tree")
        derived_positions = tuple(tree.position for tree in self.trees)
        derived_species = tuple(tree.species for tree in self.trees)
        if self.positions != derived_positions or self.tree_species != derived_species:
            raise ValueError("positions and tree_species must match trees")
        cells = {(item.row, item.col) for item in self.positions}
        if len(cells) != len(self.positions):
            raise ValueError("duplicate tree positions are forbidden")
        tree_ids = {item.tree_id for item in self.trees}
        if len(tree_ids) != len(self.trees):
            raise ValueError("duplicate tree ids are forbidden")
        if len(set(self.source_candidate_ids)) != len(self.source_candidate_ids):
            raise ValueError("duplicate candidate evidence references are forbidden")
        return self

    def placements(self) -> tuple[TreePlacement, ...]:
        return tuple(tree.to_placement() for tree in self.trees)


class PlannerReplacementOutput(AgentModel):
    """One model-proposed replacement for an Auditor-rejected tree."""

    rejected_tree_id: str = Field(
        min_length=1,
        max_length=100,
        description="Exact tree_id named in the authoritative CorrectionRequest.",
    )
    position: GridPosition = Field(
        description="One free position from the supplied ranked MCP candidates."
    )
    species: TreeSpecies
    evidence_summary: str = Field(min_length=1, max_length=500)


class PlannerRevisionOutput(AgentModel):
    """Partial Planner patch; accepted trees are application-owned."""

    correction_request_id: str = Field(
        min_length=1,
        max_length=100,
        description="Exact correction_request_id supplied by the authoritative Auditor.",
    )
    replacements: tuple[PlannerReplacementOutput, ...] = Field(
        min_length=1,
        max_length=30,
        description=(
            "Partial patch with exactly one replacement per rejected tree; never repeat "
            "accepted trees or return the complete layout."
        ),
    )
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = ()


class PlannerRevision(AgentModel):
    proposal: PlannerProposal
    correction_request_id: str = Field(min_length=1)
    replaced_tree_ids: tuple[str, ...]
    retained_tree_ids: tuple[str, ...]
    decision_summary: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def revision_is_disjoint(self) -> Self:
        if self.proposal.revision < 1:
            raise ValueError("planner revision must have revision >= 1")
        if not self.replaced_tree_ids:
            raise ValueError("revision must replace at least one rejected tree")
        if set(self.replaced_tree_ids) & set(self.retained_tree_ids):
            raise ValueError("replaced and retained tree ids must be disjoint")
        return self


class AuditFinding(AgentModel):
    code: str = Field(min_length=1, max_length=100)
    tree_id: str | None = None
    position: GridPosition | None = None
    rule_applied: str = Field(min_length=1, max_length=500)
    measured_result: str = Field(min_length=1, max_length=500)
    correction: str = Field(min_length=1, max_length=500)


_AUDIT_PLACEHOLDERS = frozenset({"none", "null", "n/a"})


def _reject_audit_placeholder(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if stripped.casefold() in _AUDIT_PLACEHOLDERS:
        raise ValueError(f"{field_name} must not be a placeholder")
    return stripped


class CorrectionRequest(AgentModel):
    correction_request_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    rejected_tree_ids: tuple[str, ...]
    violation_codes: tuple[str, ...]
    instruction: str = Field(min_length=1, max_length=1000)
    next_action: Literal["revise_rejected_positions"] = "revise_rejected_positions"

    @field_validator("correction_request_id", "proposal_id")
    @classmethod
    def identifiers_are_not_placeholders(cls, value: str, info: ValidationInfo) -> str:
        return _reject_audit_placeholder(value, field_name=info.field_name)

    @field_validator("rejected_tree_ids", "violation_codes")
    @classmethod
    def identifier_lists_have_no_placeholders(
        cls, value: tuple[str, ...], info: ValidationInfo
    ) -> tuple[str, ...]:
        return tuple(_reject_audit_placeholder(item, field_name=info.field_name) for item in value)

    @model_validator(mode="after")
    def has_rejections(self) -> Self:
        if not self.rejected_tree_ids or not self.violation_codes:
            raise ValueError("correction request requires rejected trees and violations")
        return self


class AuditorAssessmentOutput(AgentModel):
    """Narrative-only Auditor LLM output without authoritative audit data."""

    assessment_summary: str = Field(min_length=1, max_length=1000)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = ()

    @field_validator("assessment_summary", "evidence_summary")
    @classmethod
    def summaries_are_not_placeholders(cls, value: str, info: ValidationInfo) -> str:
        return _reject_audit_placeholder(value, field_name=info.field_name)


class AuditorOutput(AgentModel):
    """Application-owned audit data derived from the proposal and validation tool."""

    proposal_id: str = Field(min_length=1)
    approved: bool
    tool_result_reference: str = Field(min_length=1)
    violations: tuple[AuditFinding, ...]
    accepted_positions: tuple[GridPosition, ...]
    rejected_positions: tuple[GridPosition, ...]
    correction_request: CorrectionRequest | None = None
    next_action: Literal["climate_analysis", "revise_rejected_positions"]

    @field_validator("proposal_id", "tool_result_reference")
    @classmethod
    def references_are_not_placeholders(cls, value: str, info: ValidationInfo) -> str:
        return _reject_audit_placeholder(value, field_name=info.field_name)

    @model_validator(mode="after")
    def audit_consistency(self) -> Self:
        if self.approved and (
            self.violations or self.rejected_positions or self.correction_request
        ):
            raise ValueError("approved audit cannot contain violations or correction request")
        if self.approved and not self.accepted_positions:
            raise ValueError("approved audit requires accepted positions")
        if not self.approved and (
            not self.violations or not self.rejected_positions or self.correction_request is None
        ):
            raise ValueError(
                "rejected audit requires violations, rejected positions and correction request"
            )
        if self.correction_request is not None:
            correction = self.correction_request
            if correction.proposal_id != self.proposal_id:
                raise ValueError("correction request proposal_id must match audit proposal_id")
            finding_tree_ids = {item.tree_id for item in self.violations if item.tree_id}
            if set(correction.rejected_tree_ids) != finding_tree_ids:
                raise ValueError("correction rejected_tree_ids must match audit findings")
            if set(correction.violation_codes) != {item.code for item in self.violations}:
                raise ValueError("correction violation_codes must match audit findings")
        required_action = "climate_analysis" if self.approved else "revise_rejected_positions"
        if self.next_action != required_action:
            raise ValueError(f"audit next_action must be {required_action}")
        return self


class AuditReport(AuditorOutput):
    """Application-owned audit record with technical UTC metadata."""

    assessment_summary: str = Field(min_length=1, max_length=1000)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = ()
    validation_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("validation_timestamp")
    @classmethod
    def validation_timestamp_must_be_aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("validation_timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @classmethod
    def from_output(
        cls,
        output: AuditorAssessmentOutput,
        *,
        authoritative_output: AuditorOutput,
        validation_timestamp: datetime | None = None,
    ) -> Self:
        """Combine narrative LLM text with application-owned validated audit data."""
        return cls.model_validate(
            {
                **authoritative_output.model_dump(exclude_none=True),
                **output.model_dump(),
                "validation_timestamp": validation_timestamp or datetime.now(UTC),
            }
        )


class MetricComparison(AgentModel):
    metric_name: str = Field(min_length=1)
    baseline_value: float
    layout_value: float
    difference: float
    unit: str = Field(min_length=1)
    evidence_reference: str = Field(min_length=1)


class TradeOffAssessment(AgentModel):
    topic: str = Field(min_length=1)
    assessment: str = Field(min_length=1, max_length=1000)
    evidence_references: tuple[str, ...]

    @field_validator("evidence_references")
    @classmethod
    def evidence_required(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(value) != len(set(value)):
            raise ValueError("trade-off requires unique evidence references")
        return value


_FORBIDDEN_CLIMATE_NARRATIVE_TOKENS = (
    "compare_scenarios",
    "evaluate_tree_layout",
    "optimize_tree_layout",
    "simulate_temperature",
    "proposal_id",
    "scenario_id",
    "run_id",
    "tool_reference",
)


def _validate_climate_narrative(value: str) -> str:
    """Reject numeric claims and technical references from model-owned prose."""
    if re.search(r"\d", value):
        raise ValueError("climate narrative must not contain numeric claims")
    normalized = value.casefold()
    if any(token in normalized for token in _FORBIDDEN_CLIMATE_NARRATIVE_TOKENS):
        raise ValueError("climate narrative must not contain tool references or identifiers")
    return value


class ClimateTradeOffOutput(AgentModel):
    """One purely narrative trade-off without measurements or references."""

    topic: str = Field(min_length=1, max_length=200)
    assessment: str = Field(min_length=1, max_length=1000)

    @field_validator("topic", "assessment")
    @classmethod
    def narrative_only(cls, value: str) -> str:
        return _validate_climate_narrative(value)


class ClimateAssessmentOutput(AgentModel):
    """LLM-owned climate interpretation without authoritative technical data."""

    assessment_summary: str = Field(min_length=1, max_length=1200)
    trade_offs: tuple[ClimateTradeOffOutput, ...] = Field(min_length=1, max_length=5)
    recommendation: str = Field(min_length=1, max_length=1500)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = Field(max_length=10)

    @field_validator("assessment_summary", "recommendation", "evidence_summary")
    @classmethod
    def narrative_only(cls, value: str) -> str:
        return _validate_climate_narrative(value)

    @field_validator("trade_offs")
    @classmethod
    def unique_trade_offs(
        cls,
        value: tuple[ClimateTradeOffOutput, ...],
    ) -> tuple[ClimateTradeOffOutput, ...]:
        topics = tuple(item.topic.casefold() for item in value)
        if len(topics) != len(set(topics)):
            raise ValueError("climate trade-off topics must be unique")
        return value

    @field_validator("assumptions")
    @classmethod
    def narrative_assumptions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("climate assumptions must be unique")
        return tuple(_validate_climate_narrative(item) for item in value)


class ClimateAnalysisReport(AgentModel):
    scenario_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    optimizer_run_id: str = Field(min_length=1)
    layout_score: float = Field(ge=-1, le=1)
    example_layout_score: float = Field(ge=-1, le=1)
    optimized_layout_score: float = Field(ge=-1, le=1)
    metrics: tuple[MetricComparison, ...]
    baseline_differences: dict[str, float]
    comparison_definition: Literal["layout_minus_baseline"]
    assessment_summary: str = Field(min_length=1, max_length=1200)
    trade_offs: tuple[TradeOffAssessment, ...]
    recommendation: str = Field(min_length=1, max_length=1500)
    evidence_summary: str = Field(min_length=1, max_length=1000)
    assumptions: tuple[str, ...] = ()
    evidence_references: tuple[str, ...]

    @model_validator(mode="after")
    def report_has_evidence(self) -> Self:
        if not self.metrics or not self.evidence_references:
            raise ValueError("analysis requires metrics and evidence references")
        if len(set(self.evidence_references)) != len(self.evidence_references):
            raise ValueError("duplicate evidence references are forbidden")
        expected_differences = {
            "mean_temperature_k",
            "p95_temperature_k",
            "hot_area_m2",
            "path_temperature_k",
        }
        if set(self.baseline_differences) != expected_differences:
            raise ValueError("analysis requires the complete compare_scenarios result")
        return self

    @classmethod
    def from_output(
        cls,
        output: ClimateAssessmentOutput,
        *,
        scenario_id: str,
        proposal_id: str,
        optimizer_result: Mapping[str, object],
        simulation_result: Mapping[str, object],
        evaluation_result: Mapping[str, object],
        comparison_result: Mapping[str, object],
    ) -> Self:
        """Merge narrative interpretation with exact application-owned tool values."""

        def mapping(value: object, field_name: str) -> Mapping[str, object]:
            if not isinstance(value, Mapping):
                raise ValueError(f"INVALID_TOOL_OUTPUT: {field_name} must be an object")
            return value

        baseline = mapping(optimizer_result.get("baseline_metrics"), "baseline_metrics")
        layout = mapping(simulation_result.get("metrics"), "simulation.metrics")
        objective = mapping(evaluation_result.get("objective"), "evaluation.objective")
        comparison_definition = comparison_result.get("definition")
        if comparison_definition != "layout_minus_baseline":
            raise ValueError("INVALID_TOOL_OUTPUT: comparison definition is invalid")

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
        metrics = tuple(
            MetricComparison(
                metric_name=metric_name,
                baseline_value=float(baseline[value_key]),
                layout_value=float(layout[value_key]),
                difference=float(comparison_result[difference_key]),
                unit=unit,
                evidence_reference=(
                    f"optimize_tree_layout:baseline_metrics.{value_key}|"
                    f"simulate_temperature:metrics.{value_key}|"
                    f"compare_scenarios:{difference_key}"
                ),
            )
            for metric_name, value_key, difference_key, unit in metric_sources
        )
        differences = {
            difference_key: float(comparison_result[difference_key])
            for _, _, difference_key, _ in metric_sources
        }
        shared_trade_off_evidence = (
            "simulate_temperature:metrics",
            "evaluate_tree_layout:objective",
            "compare_scenarios:layout_minus_baseline",
        )
        return cls(
            scenario_id=scenario_id,
            proposal_id=proposal_id,
            optimizer_run_id=str(optimizer_result["run_id"]),
            layout_score=float(objective["total_score"]),
            example_layout_score=float(optimizer_result["example_score"]),
            optimized_layout_score=float(optimizer_result["score"]),
            metrics=metrics,
            baseline_differences=differences,
            comparison_definition=comparison_definition,
            assessment_summary=output.assessment_summary,
            trade_offs=tuple(
                TradeOffAssessment(
                    topic=item.topic,
                    assessment=item.assessment,
                    evidence_references=shared_trade_off_evidence,
                )
                for item in output.trade_offs
            ),
            recommendation=output.recommendation,
            evidence_summary=output.evidence_summary,
            assumptions=output.assumptions,
            evidence_references=(
                "validate_tree_layout:latest",
                "optimize_tree_layout:reference",
                "simulate_temperature:metrics",
                "evaluate_tree_layout:objective",
                "compare_scenarios:layout_minus_baseline",
            ),
        )


class CoordinatorFinalDecision(AgentModel):
    """Complete application-owned final decision."""

    selected_layout_id: str = Field(min_length=1)
    approved: bool
    decision_summary: str = Field(min_length=1, max_length=1500)
    decisive_metrics: tuple[MetricComparison, ...]
    accepted_trade_offs: tuple[str, ...]
    unresolved_limitations: tuple[str, ...]
    recommendation_summary: str = Field(min_length=1, max_length=1500)
    data_sources: tuple[str, ...]
    final_next_action: Literal["completed"] = "completed"

    @model_validator(mode="after")
    def decision_has_sources(self) -> Self:
        if not self.decisive_metrics or not self.data_sources:
            raise ValueError("final decision requires measured metrics and data sources")
        return self

    @classmethod
    def from_output(
        cls,
        output: CoordinatorFinalAssessmentOutput,
        *,
        selected_layout: LayoutSelectionCandidate,
    ) -> Self:
        """Merge narrative assessment with one application-selected audited layout."""
        if not selected_layout.audit_approved:
            raise ValueError("UNAUDITED_FINAL_LAYOUT: selected layout is not approved")
        return cls(
            selected_layout_id=selected_layout.layout_id,
            approved=True,
            decision_summary=output.decision_summary,
            decisive_metrics=selected_layout.metric_comparisons,
            accepted_trade_offs=output.accepted_trade_offs,
            unresolved_limitations=output.unresolved_limitations,
            recommendation_summary=output.recommendation_summary,
            data_sources=selected_layout.data_sources,
            final_next_action="completed",
        )


_FORBIDDEN_FINAL_NARRATIVE_TOKENS = (
    "selected_layout_id",
    "approved",
    "final_next_action",
    "layout_id",
    "proposal_id",
    "run_id",
    "total_score",
    "tool_reference",
    "load_baseline_and_plan",
)


def _validate_final_narrative(value: str) -> str:
    value = _validate_climate_narrative(value)
    normalized = value.casefold()
    if any(token in normalized for token in _FORBIDDEN_FINAL_NARRATIVE_TOKENS):
        raise ValueError("final narrative must not contain control fields or identifiers")
    return value


class CoordinatorFinalAssessmentOutput(AgentModel):
    """Narrative-only final Coordinator output without authoritative decisions."""

    decision_summary: str = Field(min_length=1, max_length=1500)
    accepted_trade_offs: tuple[str, ...] = Field(max_length=10)
    unresolved_limitations: tuple[str, ...] = Field(max_length=10)
    recommendation_summary: str = Field(min_length=1, max_length=1500)

    @field_validator("decision_summary", "recommendation_summary")
    @classmethod
    def summaries_are_narrative_only(cls, value: str) -> str:
        return _validate_final_narrative(value)

    @field_validator("accepted_trade_offs", "unresolved_limitations")
    @classmethod
    def lists_are_narrative_only(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("final narrative lists must contain unique values")
        return tuple(_validate_final_narrative(item) for item in value)


class SimulationMetricMetadata(AgentModel):
    """Known structured values that are not scalar selection metrics."""

    modeled_quantity: Literal["modeled_urban_surface_temperature"]
    time_series: tuple[TimeStepMetrics, ...]


class SimulationMetricBundle(AgentModel):
    """Strict separation of scalar metrics from structured simulation metadata."""

    numeric_metrics: dict[str, float]
    metadata: SimulationMetricMetadata

    @field_validator("numeric_metrics", mode="before")
    @classmethod
    def numeric_metrics_are_numbers(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            raise ValueError("numeric_metrics must be an object")
        for metric_name, metric_value in value.items():
            if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)):
                raise ValueError(f"numeric metric {metric_name!r} must be a number")
        return value


class LayoutSelectionCandidate(AgentModel):
    """Application-owned audited layout and exact tool evidence for final selection."""

    layout_id: str = Field(min_length=1, max_length=200)
    source: Literal["planner", "optimizer"]
    trees: tuple[TreePlacement, ...] = Field(min_length=1, max_length=30)
    cost_units: float = Field(ge=0)
    audit_approved: bool
    audit_tool_reference: str = Field(min_length=1, max_length=200)
    objective_score: float | None = Field(default=None, ge=-1, le=1)
    raw_metrics: dict[str, float] = Field(default_factory=dict)
    metric_metadata: SimulationMetricMetadata | None = None
    metric_comparisons: tuple[MetricComparison, ...] = ()
    data_sources: tuple[str, ...]

    @model_validator(mode="after")
    def approved_candidate_has_complete_evidence(self) -> Self:
        if self.audit_approved and (
            self.objective_score is None
            or not self.raw_metrics
            or self.metric_metadata is None
            or not self.metric_comparisons
            or not self.data_sources
        ):
            raise ValueError("approved layout candidate requires complete tool evidence")
        return self


class AgentRunStatus(AgentModel):
    run_id: str = Field(min_length=1)
    status: AgentRunState
    provider: AgentProvider
    model: str | None = None
    session_id: str | None = None
    workflow: WorkflowVariant | None = None
    workflow_phase: str = Field(min_length=1)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    llm_call_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    revision_count: int = Field(default=0, ge=0, le=2)
    message: str = Field(default="", max_length=1000)
    error_code: str | None = None


class AgentOutputValidationAttempt(AgentModel):
    """One redacted structured-output validation attempt."""

    error_types: tuple[str, ...] = Field(min_length=1, max_length=20)
    field_paths: tuple[str, ...] = Field(max_length=20)
    invalid_value_summaries: dict[str, str] = Field(default_factory=dict, max_length=20)
    response_preview: str = Field(max_length=240)


class InvalidAgentOutputDiagnostic(AgentModel):
    """Redacted, bounded details retaining initial and repair failures."""

    error_code: Literal["INVALID_AGENT_OUTPUT"] = "INVALID_AGENT_OUTPUT"
    agent_role: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=200)
    expected_schema: str = Field(min_length=1, max_length=200)
    error_types: tuple[str, ...] = Field(min_length=1, max_length=20)
    field_paths: tuple[str, ...] = Field(max_length=20)
    invalid_value_summaries: dict[str, str] = Field(default_factory=dict, max_length=20)
    response_preview: str = Field(max_length=240)
    validation_attempts: int = Field(ge=1, le=2)
    repair_attempts: int = Field(ge=0, le=1)
    native_output_schema: bool
    initial_validation_error: AgentOutputValidationAttempt | None = None
    repair_validation_error: AgentOutputValidationAttempt | None = None
    raw_response_stored: Literal[False] = False


class AnalystMetricMismatchDiagnostic(AgentModel):
    """Safe application-versus-model metric mismatch without raw model content."""

    error_code: Literal["ANALYST_METRIC_MISMATCH"] = "ANALYST_METRIC_MISMATCH"
    field: str = Field(min_length=1, max_length=100)
    tool_value: JsonValue
    model_value: JsonValue
    tool_source: str = Field(min_length=1, max_length=200)
    workflow_phase: Literal["analysis"] = "analysis"
    role: Literal["climate_analyst"] = "climate_analyst"
    raw_response_stored: Literal[False] = False


class OutputSerializationDiagnostic(AgentModel):
    """Safe classification for a post-validation ADK serialization failure."""

    error_code: Literal["OUTPUT_SERIALIZATION_ERROR"] = "OUTPUT_SERIALIZATION_ERROR"
    agent_role: str = Field(min_length=1, max_length=100)
    expected_schema: str = Field(min_length=1, max_length=200)
    unsupported_type: str = Field(min_length=1, max_length=100)
    field_path: str | None = Field(default=None, max_length=300)
    raw_response_stored: Literal[False] = False


class McpToolTimeoutDiagnostic(AgentModel):
    """Safe bounded artifact for one exhausted local MCP tool timeout."""

    error_code: Literal["MCP_TOOL_TIMEOUT"] = "MCP_TOOL_TIMEOUT"
    tool_name: Literal["optimize_tree_layout"]
    configured_timeout_seconds: float = Field(ge=15, le=180)
    elapsed_seconds: float = Field(ge=0)
    workflow_phase: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=100)


class ToolResultSchemaDiagnostic(AgentModel):
    """Bounded diagnostic for one invalid field in a deterministic tool result."""

    error_code: Literal["TOOL_RESULT_SCHEMA_ERROR"] = "TOOL_RESULT_SCHEMA_ERROR"
    tool_name: str = Field(min_length=1, max_length=100)
    field_path: str = Field(min_length=1, max_length=300)
    expected_type: str = Field(min_length=1, max_length=200)
    actual_type: str = Field(min_length=1, max_length=100)
    value_preview: str = Field(min_length=1, max_length=160)
    workflow_phase: str = Field(min_length=1, max_length=100)
    raw_response_stored: Literal[False] = False


class AgentToolCallRecord(AgentModel):
    call_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    started_at: datetime
    duration_ms: float = Field(ge=0)
    succeeded: bool
    input_summary: dict[str, JsonValue]
    output_summary: dict[str, JsonValue]
    error_code: str | None = None


class AgentHandoffRecord(AgentModel):
    handoff_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    source_agent: str = Field(min_length=1)
    target_agent: str = Field(min_length=1)
    task_summary: str = Field(min_length=1, max_length=1000)
    proposal_id: str | None = None
    revision: int | None = Field(default=None, ge=0, le=2)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentArtifactRecord(AgentModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def relative_path_only(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if normalized.startswith("/") or ":" in normalized or ".." in normalized.split("/"):
            raise ValueError("artifact path must be relative and confined")
        return normalized


class AgentRunManifest(AgentModel):
    schema_version: str = AGENT_SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    mode: Literal["demo", "live"]
    provider: AgentProvider
    model: str = Field(min_length=1)
    workflow: WorkflowVariant
    scenario_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    invocation_id: str = Field(min_length=1)
    started_at: datetime
    ended_at: datetime
    status: AgentRunState
    agent_call_count: int = Field(ge=0)
    llm_call_count: int = Field(ge=0)
    tool_call_count: int = Field(ge=0)
    revision_count: int = Field(ge=0, le=2)
    final_layout_id: str | None = None
    artifacts: tuple[AgentArtifactRecord, ...]
    error_status: str | None = None
