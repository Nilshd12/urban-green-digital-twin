"""Pydantic-validated inputs and common structured output for domain MCP tools."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from urban_green_digital_twin.domain.enums import SimulationBackend, TreeSpecies
from urban_green_digital_twin.domain.models import TreePlacement
from urban_green_digital_twin.optimization.models import ObjectiveWeights


class ToolModel(BaseModel):
    """Strict finite MCP boundary model."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ToolError(ToolModel):
    code: str
    message: str
    retryable: bool = False
    remediation: str | None = None


class ToolResponse(ToolModel):
    """Structured success/failure envelope that never exposes stack traces."""

    schema_version: str = "1.0.0"
    tool_name: str
    ok: bool
    data: dict[str, JsonValue] | None = None
    error: ToolError | None = None
    duration_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.ok == (self.error is not None) or self.ok == (self.data is None):
            raise ValueError("successful responses require data; failures require error")
        return self


class ScenarioInput(ToolModel):
    scenario_id: str = Field(default="demo-city-square-v1", pattern=r"^[A-Za-z0-9._-]+$")


class HeatIslandInput(ScenarioInput):
    backend: SimulationBackend = SimulationBackend.NUMPY
    seed: int = 42
    threshold_c: float = 50.0
    connectivity: int = Field(default=8, ge=4, le=8)
    max_results: int = Field(default=20, gt=0, le=100)


class CandidateInput(HeatIslandInput):
    candidate_limit: int = Field(default=60, gt=0, le=100)
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies)


class LayoutInput(ScenarioInput):
    trees: tuple[TreePlacement, ...]
    budget_units: float = Field(default=30_000, gt=0)
    tree_count: int = Field(default=6, gt=0, le=30)


class SimulationToolInput(ScenarioInput):
    layout_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]+$")
    trees: tuple[TreePlacement, ...] = ()
    backend: SimulationBackend = SimulationBackend.NUMPY
    seed: int = 42
    hot_threshold_c: float = 50.0


class EvaluationInput(SimulationToolInput):
    budget_units: float = Field(default=30_000, gt=0)
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)


class OptimizeToolInput(ScenarioInput):
    run_id: str = Field(default="mcp-optimization", pattern=r"^[A-Za-z0-9_-]+$")
    backend: SimulationBackend = SimulationBackend.NUMPY
    seed: int = 42
    tree_count: int = Field(default=2, gt=0, le=10)
    budget_units: float = Field(default=12_000, gt=0)
    max_candidates: int = Field(default=12, gt=0, le=60)
    max_local_rounds: int = Field(default=1, ge=0, le=12)
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies)
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)


class ExportInput(ToolModel):
    run_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    filename: str = Field(default="optimization-summary.json", pattern=r"^[A-Za-z0-9_.-]+\.json$")
