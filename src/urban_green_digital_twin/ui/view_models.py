"""UI-specific immutable view models without Streamlit dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from urban_green_digital_twin.domain.models import SimulationResult, TreePlacement, UrbanScenario
from urban_green_digital_twin.events import RunEvent
from urban_green_digital_twin.optimization.service import OptimizationRunData


class RunSelection(StrEnum):
    """User-visible deterministic run choices."""

    BASELINE = "baseline"
    LAYOUT = "layout"
    COMPARISON = "comparison"


class UiError(BaseModel):
    """Safe UI error with a stable code and actionable remediation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    remediation: str = Field(min_length=1)
    technical_detail: str | None = None


@dataclass(frozen=True)
class SimulationView:
    """One scenario/result pair prepared for figures and metrics."""

    label: str
    scenario: UrbanScenario
    result: SimulationResult
    additional_trees: tuple[TreePlacement, ...]
    artifact_directory: str | None = None


@dataclass(frozen=True)
class UiRunBundle:
    """Complete UI response for one explicit user action."""

    run_id: str
    selection: RunSelection
    baseline: SimulationView | None
    layout: SimulationView | None
    events: tuple[RunEvent, ...]
    error: UiError | None = None

    @property
    def succeeded(self) -> bool:
        """Return whether at least one requested result exists without an error."""
        return self.error is None and (self.baseline is not None or self.layout is not None)


@dataclass(frozen=True)
class OptimizationUiBundle:
    """UI response for one deterministic optimization run."""

    run: OptimizationRunData | None
    artifact_directory: str | None
    error: UiError | None = None

    @property
    def succeeded(self) -> bool:
        return self.run is not None and self.error is None
