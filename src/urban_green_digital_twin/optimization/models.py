"""Strict contracts for deterministic constraints, scoring and optimization."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from urban_green_digital_twin.domain.enums import SimulationBackend, TreeSpecies
from urban_green_digital_twin.domain.models import (
    ArtifactRecord,
    GridPosition,
    SimulationMetrics,
    TreePlacement,
)

OPTIMIZATION_SCHEMA_VERSION = "1.0.0"


class OptimizationModel(BaseModel):
    """Immutable, finite and strict base for optimization boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ConstraintCode(StrEnum):
    """Stable codes for every hard site-layout rule."""

    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    NOT_PLANTABLE = "NOT_PLANTABLE"
    BUILDING_OCCUPIED = "BUILDING_OCCUPIED"
    NORMAL_PATH_OCCUPIED = "NORMAL_PATH_OCCUPIED"
    IMPORTANT_PATH_OCCUPIED = "IMPORTANT_PATH_OCCUPIED"
    UTILITY_PROTECTION_OCCUPIED = "UTILITY_PROTECTION_OCCUPIED"
    RESTRICTED_ZONE_OCCUPIED = "RESTRICTED_ZONE_OCCUPIED"
    CANOPY_BUILDING_CLEARANCE = "CANOPY_BUILDING_CLEARANCE"
    CANOPY_RESTRICTED_CLEARANCE = "CANOPY_RESTRICTED_CLEARANCE"
    EXISTING_TREE_CLEARANCE = "EXISTING_TREE_CLEARANCE"
    NEW_TREE_CLEARANCE = "NEW_TREE_CLEARANCE"
    UTILITY_CLEARANCE = "UTILITY_CLEARANCE"
    IMPORTANT_PATH_CLEARANCE = "IMPORTANT_PATH_CLEARANCE"
    DUPLICATE_TREE_CELL = "DUPLICATE_TREE_CELL"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    UNKNOWN_TREE_SPECIES = "UNKNOWN_TREE_SPECIES"


class ConstraintViolation(OptimizationModel):
    """One independently testable hard-rule violation in presentation-safe German."""

    code: ConstraintCode
    tree_id: str | None = None
    position: GridPosition | None = None
    description_de: str = Field(min_length=1, max_length=500)
    measured_value: float | None = None
    allowed_limit: float | None = None
    unit: str | None = Field(default=None, max_length=30)
    severity: Literal["hard"] = "hard"
    correction_de: str = Field(min_length=1, max_length=500)


class ConstraintResult(OptimizationModel):
    """Complete hard-constraint result; violations are never reduced to a penalty."""

    valid: bool
    violations: tuple[ConstraintViolation, ...] = ()
    total_cost_units: float = Field(ge=0)
    budget_units: float = Field(gt=0)
    constraint_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def consistency(self) -> Self:
        if self.valid == bool(self.violations):
            raise ValueError("valid must be true exactly when violations are empty")
        return self


class ObjectiveWeights(OptimizationModel):
    """User-configurable weights whose sum must be one."""

    mean_temperature: float = Field(default=0.30, ge=0, le=1)
    p95_temperature: float = Field(default=0.25, ge=0, le=1)
    hot_area: float = Field(default=0.25, ge=0, le=1)
    important_paths: float = Field(default=0.20, ge=0, le=1)

    @model_validator(mode="after")
    def sum_to_one(self) -> Self:
        if abs(sum(self.as_tuple()) - 1.0) > 1e-6:
            raise ValueError("Die Summe der Zielfunktionsgewichte muss 1,0 ergeben")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.mean_temperature,
            self.p95_temperature,
            self.hot_area,
            self.important_paths,
        )


class ObjectiveComponent(OptimizationModel):
    """Transparent raw and normalized contribution of one objective."""

    name: str
    baseline_value: float
    layout_value: float
    absolute_improvement: float
    normalized_improvement: float = Field(ge=-1, le=1)
    weight: float = Field(ge=0, le=1)
    weighted_score: float = Field(ge=-1, le=1)
    unit: str


class ObjectiveBreakdown(OptimizationModel):
    """Weighted climate/path score plus separately disclosed soft penalties."""

    components: tuple[ObjectiveComponent, ...]
    weighted_benefit_score: float = Field(ge=-1, le=1)
    concentration_penalty: float = Field(ge=0, le=1)
    cost_efficiency_penalty: float = Field(ge=0, le=1)
    similarity_penalty: float = Field(ge=0, le=1)
    total_soft_penalty: float = Field(ge=0, le=1)
    total_score: float = Field(ge=-1, le=1)
    path_temperature_component: float = Field(ge=-1, le=1)
    path_shade_component: float = Field(ge=-1, le=1)


class CandidateScore(OptimizationModel):
    """Visible deterministic pre-score; it never replaces simulation evaluation."""

    local_temperature: float = Field(ge=0, le=1)
    heat_island_proximity: float = Field(ge=0, le=1)
    important_path_proximity: float = Field(ge=0, le=1)
    unshaded_potential: float = Field(ge=0, le=1)
    spatial_distribution: float = Field(ge=0, le=1)
    canopy_influence: float = Field(ge=0, le=1)
    total: float = Field(ge=0, le=1)


class CandidateCell(OptimizationModel):
    """One prechecked grid position with visible score components."""

    candidate_id: str = Field(min_length=1)
    position: GridPosition
    allowed_species: tuple[TreeSpecies, ...]
    score: CandidateScore
    local_temperature_c: float
    distance_to_important_path_m: float = Field(ge=0)
    existing_shadow_fraction: float = Field(ge=0, le=1)


class HeatIsland(OptimizationModel):
    """Connected hot-cell component used by candidate preselection."""

    island_id: str
    cell_count: int = Field(gt=0)
    area_m2: float = Field(gt=0)
    peak_temperature_c: float
    mean_temperature_c: float
    centroid: GridPosition
    row_min: int = Field(ge=0)
    row_max: int = Field(ge=0)
    col_min: int = Field(ge=0)
    col_max: int = Field(ge=0)
    cells: tuple[GridPosition, ...]


class RejectedCandidate(OptimizationModel):
    """Candidate or layout option rejected before selection, including a reason."""

    candidate_id: str
    position: GridPosition
    species: TreeSpecies | None = None
    round_no: int = Field(ge=0)
    reason_code: str
    reason_de: str
    violations: tuple[ConstraintViolation, ...] = ()


class OptimizationConfig(OptimizationModel):
    """Central optimization parameters and synthetic demonstration costs."""

    tree_count: int = Field(default=6, gt=0, le=30)
    budget_units: float = Field(default=30_000, gt=0)
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies)
    max_candidates: int = Field(default=60, gt=0, le=500)
    max_local_rounds: int = Field(default=12, ge=0, le=100)
    greedy_candidates_per_round: int = Field(default=12, gt=0, le=60)
    local_candidates_per_round: int = Field(default=10, gt=0, le=60)
    seed: int = 42
    backend: SimulationBackend = SimulationBackend.JAX
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)
    hot_threshold_c: float = 50.0
    minimum_improvement: float = Field(default=1e-6, ge=0)
    min_existing_tree_distance_m: float = Field(default=6.0, ge=0)
    min_new_tree_distance_m: float = Field(default=6.0, ge=0)
    min_building_clearance_m: float = Field(default=0.0, ge=0)
    min_restricted_clearance_m: float = Field(default=1.0, ge=0)
    min_utility_clearance_m: float = Field(default=2.0, ge=0)
    min_important_path_clearance_m: float = Field(default=2.0, ge=0)
    mean_normalization_k: float = Field(default=1.0, gt=0)
    p95_normalization_k: float = Field(default=2.0, gt=0)
    hot_area_normalization_m2: float = Field(default=400.0, gt=0)
    path_temperature_normalization_k: float = Field(default=2.0, gt=0)
    path_shade_normalization_fraction: float = Field(default=0.10, gt=0)
    tree_costs: dict[TreeSpecies, float] = Field(
        default_factory=lambda: {
            TreeSpecies.SMALL: 2_500.0,
            TreeSpecies.MEDIUM: 4_000.0,
            TreeSpecies.LARGE: 6_000.0,
        }
    )

    @field_validator("allowed_species")
    @classmethod
    def unique_species(cls, value: tuple[TreeSpecies, ...]) -> tuple[TreeSpecies, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("allowed_species muss mindestens eine eindeutige Baumart enthalten")
        return value

    @model_validator(mode="after")
    def validate_costs_and_budget(self) -> Self:
        if set(self.tree_costs) != set(TreeSpecies) or any(
            v <= 0 for v in self.tree_costs.values()
        ):
            raise ValueError(
                "tree_costs muss positive Kosten für SMALL, MEDIUM und LARGE enthalten"
            )
        minimum = min(self.tree_costs[item] for item in self.allowed_species)
        if self.budget_units < self.tree_count * minimum:
            raise ValueError("Budget reicht nicht für die gewünschte Baumanzahl")
        return self


class OptimizationRequest(OptimizationModel):
    """Validated public optimization command."""

    scenario_id: str = Field(default="demo-city-square-v1", min_length=1)
    config: OptimizationConfig = Field(default_factory=OptimizationConfig)


class LayoutEvaluation(OptimizationModel):
    """Constraint and simulation evaluation for one canonical layout."""

    layout_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    layout: tuple[TreePlacement, ...]
    valid: bool
    constraint_result: ConstraintResult
    metrics: SimulationMetrics | None = None
    objective: ObjectiveBreakdown | None = None
    from_cache: bool = False

    @model_validator(mode="after")
    def valid_evaluation_has_values(self) -> Self:
        if self.valid and (self.metrics is None or self.objective is None):
            raise ValueError("gültige Layoutbewertungen benötigen Kennzahlen und Zielfunktion")
        if not self.valid and self.objective is not None:
            raise ValueError("ungültige Layouts dürfen keinen Zielfunktionsscore erhalten")
        return self


class OptimizationIteration(OptimizationModel):
    """One accepted greedy step or local-search improvement."""

    phase: Literal["greedy", "local_search"]
    round_no: int = Field(ge=0)
    selected_tree: TreePlacement | None = None
    replaced_tree_id: str | None = None
    score_before: float
    score_after: float
    evaluated_layouts: int = Field(ge=0)
    rejected_candidates: int = Field(ge=0)
    duration_ms: float = Field(ge=0)
    decision_summary_de: str = Field(min_length=1)


class OptimizationTrace(OptimizationModel):
    """Complete selection trace without hidden reasoning."""

    iterations: tuple[OptimizationIteration, ...] = ()


class OptimizationStatus(StrEnum):
    """Terminal state of deterministic optimization."""

    SUCCEEDED = "succeeded"
    NO_FEASIBLE_LAYOUT = "no_feasible_layout"
    CANCELLED = "cancelled"
    FAILED = "failed"


class OptimizationResult(OptimizationModel):
    """Portable result summary shared by CLI, MCP and UI."""

    schema_version: str = OPTIMIZATION_SCHEMA_VERSION
    run_id: str
    status: OptimizationStatus
    scenario_id: str
    config: OptimizationConfig
    baseline_metrics: SimulationMetrics
    example_layout_metrics: SimulationMetrics
    example_objective: ObjectiveBreakdown
    optimized_layout: tuple[TreePlacement, ...]
    optimized_metrics: SimulationMetrics
    objective: ObjectiveBreakdown
    constraint_result: ConstraintResult
    trace: OptimizationTrace
    candidates: tuple[CandidateCell, ...]
    rejected_candidates: tuple[RejectedCandidate, ...]
    evaluated_layout_count: int = Field(ge=0)
    simulation_count: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    compile_duration_ms: float = Field(ge=0)
    total_duration_ms: float = Field(ge=0)
    mean_evaluation_duration_ms: float = Field(ge=0)
    total_cost_units: float = Field(ge=0)


class OptimizationArtifactManifest(OptimizationModel):
    """Checksummed portable optimization artifact manifest."""

    schema_version: str = OPTIMIZATION_SCHEMA_VERSION
    run_id: str
    created_at: datetime
    status: OptimizationStatus
    scenario_id: str
    backend: SimulationBackend
    seed: int
    tree_count: int = Field(gt=0)
    budget_units: float = Field(gt=0)
    weights: ObjectiveWeights
    evaluated_layout_count: int = Field(ge=0)
    rejected_candidate_count: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    total_duration_ms: float = Field(ge=0)
    artifacts: tuple[ArtifactRecord, ...]

    @field_validator("artifacts")
    @classmethod
    def require_artifacts(cls, value: tuple[ArtifactRecord, ...]) -> tuple[ArtifactRecord, ...]:
        if not value:
            raise ValueError("optimization manifest requires artifacts")
        return value

    @staticmethod
    def safe_relative_path(value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("artifact path must be safe and relative")
        return value.replace("\\", "/")
