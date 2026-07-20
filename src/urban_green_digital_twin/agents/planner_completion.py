"""Deterministic completion of Planner choices from ranked MCP candidates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from urban_green_digital_twin.agents.models import (
    AgentModel,
    NormalizedPlanningRequest,
    PlannerProposalOutput,
    PlannerTreeOutput,
)
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition
from urban_green_digital_twin.optimization.models import CandidateCell


class PlannerCandidateSelection(AgentModel):
    """Safe reference to one real ranked MCP candidate."""

    candidate_id: str = Field(min_length=1, max_length=100)
    position: GridPosition
    rank: int = Field(ge=1)


class PlannerSpeciesAdjustment(AgentModel):
    """One deterministic species correction without model reasoning."""

    position: GridPosition
    original_species: TreeSpecies
    applied_species: TreeSpecies
    reason: Literal["not_allowed", "budget"]


class PlannerCompletionRecord(AgentModel):
    """Bounded, presentation-safe record of deterministic Planner completion."""

    proposal_id: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=0, le=2)
    requested_tree_count: int = Field(gt=0, le=30)
    model_tree_count: int = Field(ge=1, le=30)
    valid_model_position_count: int = Field(ge=0, le=30)
    removed_duplicate_positions: tuple[GridPosition, ...] = ()
    removed_invalid_positions: tuple[GridPosition, ...] = ()
    supplemented_candidates: tuple[PlannerCandidateSelection, ...] = ()
    removed_excess_candidates: tuple[PlannerCandidateSelection, ...] = ()
    species_adjustments: tuple[PlannerSpeciesAdjustment, ...] = ()
    final_candidate_ids: tuple[str, ...]
    final_tree_count: int = Field(gt=0, le=30)
    final_total_cost_units: float = Field(gt=0)

    @property
    def changed(self) -> bool:
        return bool(
            self.removed_duplicate_positions
            or self.removed_invalid_positions
            or self.supplemented_candidates
            or self.removed_excess_candidates
            or self.species_adjustments
        )


@dataclass(frozen=True)
class PlannerCompletionResult:
    """Completed model choices plus their safe deterministic trace record."""

    output: PlannerProposalOutput
    record: PlannerCompletionRecord


@dataclass
class _SelectedChoice:
    choice: PlannerTreeOutput
    candidate: CandidateCell
    rank: int


def complete_planner_output(
    output: PlannerProposalOutput,
    *,
    original_request: NormalizedPlanningRequest,
    ranked_candidates: tuple[CandidateCell, ...],
    tree_costs: Mapping[TreeSpecies, float],
    proposal_id: str,
    revision_number: int,
) -> PlannerCompletionResult:
    """Complete one Planner output to the exact authoritative request size."""
    _validate_tree_costs(tree_costs)
    candidates_by_cell = {
        (candidate.position.row, candidate.position.col): (rank, candidate)
        for rank, candidate in enumerate(ranked_candidates, start=1)
    }
    if len(candidates_by_cell) != len(ranked_candidates):
        raise RuntimeError("INVALID_TOOL_OUTPUT: duplicate ranked candidate position")

    selected: list[_SelectedChoice] = []
    used_cells: set[tuple[int, int]] = set()
    duplicate_positions: list[GridPosition] = []
    invalid_positions: list[GridPosition] = []
    for choice in output.trees:
        cell = (choice.position.row, choice.position.col)
        if cell in used_cells:
            duplicate_positions.append(choice.position)
            continue
        ranked = candidates_by_cell.get(cell)
        if ranked is None:
            invalid_positions.append(choice.position)
            continue
        rank, candidate = ranked
        _eligible_species(candidate, original_request)
        used_cells.add(cell)
        selected.append(_SelectedChoice(choice=choice, candidate=candidate, rank=rank))

    valid_model_position_count = len(selected)
    removed_excess: list[PlannerCandidateSelection] = []
    if len(selected) > original_request.tree_count:
        selected.sort(key=lambda item: item.rank)
        excess = selected[original_request.tree_count :]
        selected = selected[: original_request.tree_count]
        used_cells = {
            (item.candidate.position.row, item.candidate.position.col) for item in selected
        }
        removed_excess.extend(_candidate_selection(item.candidate, item.rank) for item in excess)

    supplemented: list[PlannerCandidateSelection] = []
    if len(selected) < original_request.tree_count:
        for rank, candidate in enumerate(ranked_candidates, start=1):
            cell = (candidate.position.row, candidate.position.col)
            if cell in used_cells:
                continue
            eligible_species = _eligible_species(candidate, original_request)
            species = _cheapest_species(eligible_species, tree_costs)
            choice = PlannerTreeOutput(
                position=candidate.position,
                species=species,
                evidence_summary=(
                    f"Deterministisch aus Rang {rank} der echten MCP-Kandidatenliste ergänzt."
                ),
            )
            selected.append(_SelectedChoice(choice=choice, candidate=candidate, rank=rank))
            used_cells.add(cell)
            supplemented.append(_candidate_selection(candidate, rank))
            if len(selected) == original_request.tree_count:
                break
    if len(selected) != original_request.tree_count:
        raise RuntimeError("INFEASIBLE_REQUEST: insufficient spatially eligible MCP candidates")

    species_adjustments = _normalize_species_and_budget(
        selected,
        original_request=original_request,
        tree_costs=tree_costs,
    )
    completed_output = PlannerProposalOutput(
        trees=tuple(item.choice for item in selected),
        evidence_summary=output.evidence_summary,
        assumptions=output.assumptions,
    )
    final_candidate_ids = tuple(item.candidate.candidate_id for item in selected)
    total_cost = sum(tree_costs[item.choice.species] for item in selected)
    record = PlannerCompletionRecord(
        proposal_id=proposal_id,
        revision=revision_number,
        requested_tree_count=original_request.tree_count,
        model_tree_count=len(output.trees),
        valid_model_position_count=valid_model_position_count,
        removed_duplicate_positions=tuple(duplicate_positions),
        removed_invalid_positions=tuple(invalid_positions),
        supplemented_candidates=tuple(supplemented),
        removed_excess_candidates=tuple(removed_excess),
        species_adjustments=tuple(species_adjustments),
        final_candidate_ids=final_candidate_ids,
        final_tree_count=len(selected),
        final_total_cost_units=total_cost,
    )
    return PlannerCompletionResult(output=completed_output, record=record)


def _normalize_species_and_budget(
    selected: list[_SelectedChoice],
    *,
    original_request: NormalizedPlanningRequest,
    tree_costs: Mapping[TreeSpecies, float],
) -> list[PlannerSpeciesAdjustment]:
    adjustments: list[PlannerSpeciesAdjustment] = []
    cheapest_by_index: dict[int, TreeSpecies] = {}
    for index, item in enumerate(selected):
        eligible = _eligible_species(item.candidate, original_request)
        cheapest = _cheapest_species(eligible, tree_costs)
        cheapest_by_index[index] = cheapest
        if item.choice.species not in eligible:
            adjustments.append(
                PlannerSpeciesAdjustment(
                    position=item.choice.position,
                    original_species=item.choice.species,
                    applied_species=cheapest,
                    reason="not_allowed",
                )
            )
            item.choice = item.choice.model_copy(update={"species": cheapest})

    minimum_cost = sum(tree_costs[species] for species in cheapest_by_index.values())
    if minimum_cost > original_request.budget_units:
        raise RuntimeError(
            "PLANNER_BUDGET_INFEASIBLE: authoritative budget cannot fund requested tree count"
        )

    total_cost = sum(tree_costs[item.choice.species] for item in selected)
    if total_cost <= original_request.budget_units:
        return adjustments
    downgrade_options = []
    for index, item in enumerate(selected):
        cheapest = cheapest_by_index[index]
        saving = tree_costs[item.choice.species] - tree_costs[cheapest]
        if saving > 0:
            downgrade_options.append((-saving, item.rank, index, cheapest))
    for _, _, index, cheapest in sorted(downgrade_options):
        item = selected[index]
        original_species = item.choice.species
        total_cost -= tree_costs[original_species] - tree_costs[cheapest]
        item.choice = item.choice.model_copy(update={"species": cheapest})
        adjustments.append(
            PlannerSpeciesAdjustment(
                position=item.choice.position,
                original_species=original_species,
                applied_species=cheapest,
                reason="budget",
            )
        )
        if total_cost <= original_request.budget_units:
            break
    if total_cost > original_request.budget_units:
        raise RuntimeError(
            "PLANNER_BUDGET_INFEASIBLE: authoritative budget cannot fund requested tree count"
        )
    return adjustments


def _eligible_species(
    candidate: CandidateCell,
    request: NormalizedPlanningRequest,
) -> tuple[TreeSpecies, ...]:
    eligible = tuple(
        species for species in request.allowed_species if species in candidate.allowed_species
    )
    if not eligible:
        raise RuntimeError("INVALID_TOOL_OUTPUT: ranked candidate has no request-allowed species")
    return eligible


def _cheapest_species(
    species: tuple[TreeSpecies, ...],
    tree_costs: Mapping[TreeSpecies, float],
) -> TreeSpecies:
    return min(species, key=lambda item: (tree_costs[item], item.value))


def _validate_tree_costs(tree_costs: Mapping[TreeSpecies, float]) -> None:
    if set(tree_costs) != set(TreeSpecies) or any(
        value <= 0 or not math.isfinite(value) for value in tree_costs.values()
    ):
        raise RuntimeError("PLANNER_COST_CONFIG_INVALID: tree costs are incomplete or invalid")


def _candidate_selection(
    candidate: CandidateCell,
    rank: int,
) -> PlannerCandidateSelection:
    return PlannerCandidateSelection(
        candidate_id=candidate.candidate_id,
        position=candidate.position,
        rank=rank,
    )
