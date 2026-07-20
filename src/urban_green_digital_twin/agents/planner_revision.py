"""Deterministic merge of partial Planner revisions into complete layouts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from urban_green_digital_twin.agents.models import (
    AgentModel,
    CorrectionRequest,
    NormalizedPlanningRequest,
    PlannerProposal,
    PlannerProposalOutput,
    PlannerReplacementOutput,
    PlannerRevisionOutput,
    PlannerTreeOutput,
    ProposedTree,
)
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition
from urban_green_digital_twin.optimization.models import CandidateCell


class DiscardedRevisionReplacement(AgentModel):
    """Safe reason why one proposed replacement was not usable."""

    rejected_tree_id: str = Field(min_length=1, max_length=100)
    position: GridPosition
    reason_codes: tuple[str, ...] = Field(min_length=1)


class SelectedRevisionReplacement(AgentModel):
    """One accepted replacement backed by an actual MCP candidate."""

    rejected_tree_id: str = Field(min_length=1, max_length=100)
    candidate_id: str = Field(min_length=1, max_length=100)
    position: GridPosition
    species: TreeSpecies
    rank: int = Field(ge=1)
    source: Literal["model", "ranked_fallback"]


class PlannerRevisionMergeRecord(AgentModel):
    """Bounded trace of a partial revision merge."""

    correction_request_id: str = Field(min_length=1, max_length=100)
    previous_proposal_id: str = Field(min_length=1, max_length=100)
    revised_proposal_id: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=1, le=2)
    accepted_tree_ids: tuple[str, ...]
    rejected_tree_ids: tuple[str, ...]
    discarded_replacements: tuple[DiscardedRevisionReplacement, ...] = ()
    selected_replacements: tuple[SelectedRevisionReplacement, ...] = ()
    final_tree_count: int = Field(ge=0, le=30)
    final_total_cost_units: float = Field(ge=0)
    status: Literal["completed", "infeasible"]
    reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlannerRevisionMergeResult:
    """Complete revised choices, stable tree IDs and their safe trace."""

    output: PlannerProposalOutput
    tree_ids: tuple[str, ...]
    record: PlannerRevisionMergeRecord


@dataclass
class _ReplacementChoice:
    rejected_tree_id: str
    candidate: CandidateCell
    rank: int
    species: TreeSpecies
    evidence_summary: str
    source: Literal["model", "ranked_fallback"]


class InfeasibleRevisionError(RuntimeError):
    """Controlled failure when no real candidate can complete a revision."""

    def __init__(self, record: PlannerRevisionMergeRecord) -> None:
        self.record = record
        rejected = ",".join(record.rejected_tree_ids)
        reasons = ",".join(record.reason_codes)
        super().__init__(
            f"INFEASIBLE_REVISION: rejected_tree_ids={rejected} reason_codes={reasons}"
        )


def merge_planner_revision(
    output: PlannerRevisionOutput,
    *,
    previous: PlannerProposal,
    correction: CorrectionRequest,
    original_request: NormalizedPlanningRequest,
    ranked_candidates: tuple[CandidateCell, ...],
    tree_costs: Mapping[TreeSpecies, float],
    cell_size_m: float,
    minimum_new_tree_distance_m: float,
    revised_proposal_id: str,
) -> PlannerRevisionMergeResult:
    """Merge a partial LLM patch while retaining every accepted tree."""
    if cell_size_m <= 0 or minimum_new_tree_distance_m < 0:
        raise RuntimeError("REVISION_CONFIG_INVALID: distance configuration is invalid")
    rejected_ids = correction.rejected_tree_ids
    previous_by_id = {tree.tree_id: tree for tree in previous.trees}
    if any(tree_id not in previous_by_id for tree_id in rejected_ids):
        raise RuntimeError("INVALID_AUDIT_OUTPUT: rejected tree id is not in previous proposal")
    rejected_set = set(rejected_ids)
    accepted = tuple(tree for tree in previous.trees if tree.tree_id not in rejected_set)
    accepted_cells = {(tree.position.row, tree.position.col) for tree in accepted}
    forbidden_old_cells = {
        (
            previous_by_id[tree_id].position.row,
            previous_by_id[tree_id].position.col,
        )
        for tree_id in rejected_ids
    }
    candidates_by_cell = {
        (candidate.position.row, candidate.position.col): (rank, candidate)
        for rank, candidate in enumerate(ranked_candidates, start=1)
    }
    if len(candidates_by_cell) != len(ranked_candidates):
        raise RuntimeError("INVALID_TOOL_OUTPUT: duplicate ranked candidate position")

    discarded: list[DiscardedRevisionReplacement] = []
    selected: dict[str, _ReplacementChoice] = {}
    selected_cells: set[tuple[int, int]] = set()
    correction_matches = output.correction_request_id == correction.correction_request_id
    for replacement in output.replacements:
        reason_codes = _replacement_rejection_reasons(
            replacement,
            correction_matches=correction_matches,
            rejected_ids=rejected_set,
            already_replaced=set(selected),
            candidates_by_cell=candidates_by_cell,
            occupied_cells=accepted_cells | selected_cells,
            forbidden_old_cells=forbidden_old_cells,
            accepted=accepted,
            selected=selected,
            request=original_request,
            tree_costs=tree_costs,
            cell_size_m=cell_size_m,
            minimum_distance_m=minimum_new_tree_distance_m,
        )
        if reason_codes:
            discarded.append(
                DiscardedRevisionReplacement(
                    rejected_tree_id=replacement.rejected_tree_id,
                    position=replacement.position,
                    reason_codes=reason_codes,
                )
            )
            continue
        rank, candidate = candidates_by_cell[(replacement.position.row, replacement.position.col)]
        eligible = _eligible_species(candidate, original_request)
        species = (
            replacement.species
            if replacement.species in eligible
            else _cheapest_species(eligible, tree_costs)
        )
        selected[replacement.rejected_tree_id] = _ReplacementChoice(
            rejected_tree_id=replacement.rejected_tree_id,
            candidate=candidate,
            rank=rank,
            species=species,
            evidence_summary=replacement.evidence_summary,
            source="model",
        )
        selected_cells.add((candidate.position.row, candidate.position.col))

    unresolved_reasons: set[str] = set()
    for rejected_tree_id in rejected_ids:
        if rejected_tree_id in selected:
            continue
        fallback = _first_ranked_fallback(
            rejected_tree_id,
            ranked_candidates=ranked_candidates,
            occupied_cells=accepted_cells | selected_cells,
            forbidden_old_cells=forbidden_old_cells,
            accepted=accepted,
            selected=selected,
            request=original_request,
            tree_costs=tree_costs,
            cell_size_m=cell_size_m,
            minimum_distance_m=minimum_new_tree_distance_m,
        )
        if fallback is None:
            unresolved_reasons.add("NO_FREE_DISTANCE_COMPLIANT_CANDIDATE")
            continue
        selected[rejected_tree_id] = fallback
        selected_cells.add((fallback.candidate.position.row, fallback.candidate.position.col))

    if len(selected) != len(rejected_ids):
        partial_cost = sum(tree_costs[tree.species] for tree in accepted) + sum(
            tree_costs[item.species] for item in selected.values()
        )
        record = _record(
            previous=previous,
            correction=correction,
            revised_proposal_id=revised_proposal_id,
            accepted=accepted,
            discarded=discarded,
            selected=selected,
            final_tree_count=len(accepted) + len(selected),
            final_cost=partial_cost,
            status="infeasible",
            reason_codes=tuple(sorted(unresolved_reasons)),
        )
        raise InfeasibleRevisionError(record)

    revised_choices = _complete_layout_choices(previous, selected)
    final_cost = _normalize_replacement_budget(
        revised_choices,
        selected=selected,
        accepted_tree_ids={tree.tree_id for tree in accepted},
        request=original_request,
        tree_costs=tree_costs,
    )
    if final_cost is None:
        record = _record(
            previous=previous,
            correction=correction,
            revised_proposal_id=revised_proposal_id,
            accepted=accepted,
            discarded=discarded,
            selected=selected,
            final_tree_count=len(revised_choices),
            final_cost=sum(tree_costs[choice.species] for _, choice in revised_choices),
            status="infeasible",
            reason_codes=("BUDGET_INFEASIBLE",),
        )
        raise InfeasibleRevisionError(record)

    completed_output = PlannerProposalOutput(
        trees=tuple(choice for _, choice in revised_choices),
        evidence_summary=output.evidence_summary,
        assumptions=output.assumptions,
    )
    tree_ids = tuple(tree_id for tree_id, _ in revised_choices)
    record = _record(
        previous=previous,
        correction=correction,
        revised_proposal_id=revised_proposal_id,
        accepted=accepted,
        discarded=discarded,
        selected=selected,
        final_tree_count=len(revised_choices),
        final_cost=final_cost,
        status="completed",
    )
    return PlannerRevisionMergeResult(
        output=completed_output,
        tree_ids=tree_ids,
        record=record,
    )


def _replacement_rejection_reasons(
    replacement: PlannerReplacementOutput,
    *,
    correction_matches: bool,
    rejected_ids: set[str],
    already_replaced: set[str],
    candidates_by_cell: dict[tuple[int, int], tuple[int, CandidateCell]],
    occupied_cells: set[tuple[int, int]],
    forbidden_old_cells: set[tuple[int, int]],
    accepted: tuple[ProposedTree, ...],
    selected: dict[str, _ReplacementChoice],
    request: NormalizedPlanningRequest,
    tree_costs: Mapping[TreeSpecies, float],
    cell_size_m: float,
    minimum_distance_m: float,
) -> tuple[str, ...]:
    reasons: list[str] = []
    cell = (replacement.position.row, replacement.position.col)
    if not correction_matches:
        reasons.append("CORRECTION_REQUEST_MISMATCH")
    if replacement.rejected_tree_id not in rejected_ids:
        reasons.append("UNKNOWN_REJECTED_TREE_ID")
    elif replacement.rejected_tree_id in already_replaced:
        reasons.append("DUPLICATE_REJECTED_TREE_ID")
    ranked = candidates_by_cell.get(cell)
    if ranked is None:
        reasons.append("NOT_AN_MCP_CANDIDATE")
    if cell in occupied_cells:
        reasons.append("POSITION_ALREADY_OCCUPIED")
    if cell in forbidden_old_cells:
        reasons.append("REJECTED_POSITION_REUSED")
    if ranked is not None:
        _, candidate = ranked
        try:
            eligible_species = _eligible_species(candidate, request)
        except RuntimeError:
            reasons.append("NO_ALLOWED_SPECIES")
        else:
            if replacement.species not in eligible_species:
                reasons.append("SPECIES_NOT_ALLOWED_AT_CANDIDATE")
            if (
                _minimum_layout_cost(
                    accepted=accepted,
                    selected=selected,
                    candidate_species=eligible_species,
                    request=request,
                    tree_costs=tree_costs,
                )
                > request.budget_units
            ):
                reasons.append("BUDGET_INFEASIBLE_FOR_CANDIDATE")
        if not _distance_compliant(
            candidate.position,
            accepted=accepted,
            selected=selected,
            cell_size_m=cell_size_m,
            minimum_distance_m=minimum_distance_m,
        ):
            reasons.append("MIN_NEW_TREE_DISTANCE")
    return tuple(dict.fromkeys(reasons))


def _first_ranked_fallback(
    rejected_tree_id: str,
    *,
    ranked_candidates: tuple[CandidateCell, ...],
    occupied_cells: set[tuple[int, int]],
    forbidden_old_cells: set[tuple[int, int]],
    accepted: tuple[ProposedTree, ...],
    selected: dict[str, _ReplacementChoice],
    request: NormalizedPlanningRequest,
    tree_costs: Mapping[TreeSpecies, float],
    cell_size_m: float,
    minimum_distance_m: float,
) -> _ReplacementChoice | None:
    for rank, candidate in enumerate(ranked_candidates, start=1):
        cell = (candidate.position.row, candidate.position.col)
        if cell in occupied_cells or cell in forbidden_old_cells:
            continue
        try:
            eligible = _eligible_species(candidate, request)
        except RuntimeError:
            continue
        if (
            _minimum_layout_cost(
                accepted=accepted,
                selected=selected,
                candidate_species=eligible,
                request=request,
                tree_costs=tree_costs,
            )
            > request.budget_units
        ):
            continue
        if not _distance_compliant(
            candidate.position,
            accepted=accepted,
            selected=selected,
            cell_size_m=cell_size_m,
            minimum_distance_m=minimum_distance_m,
        ):
            continue
        return _ReplacementChoice(
            rejected_tree_id=rejected_tree_id,
            candidate=candidate,
            rank=rank,
            species=_cheapest_species(eligible, tree_costs),
            evidence_summary=(
                f"Deterministischer Ersatz aus Rang {rank} der echten MCP-Kandidatenliste."
            ),
            source="ranked_fallback",
        )
    return None


def _distance_compliant(
    position: GridPosition,
    *,
    accepted: tuple[ProposedTree, ...],
    selected: dict[str, _ReplacementChoice],
    cell_size_m: float,
    minimum_distance_m: float,
) -> bool:
    other_positions = [tree.position for tree in accepted]
    other_positions.extend(item.candidate.position for item in selected.values())
    return all(
        math.hypot(position.row - other.row, position.col - other.col) * cell_size_m
        >= minimum_distance_m
        for other in other_positions
    )


def _complete_layout_choices(
    previous: PlannerProposal,
    selected: dict[str, _ReplacementChoice],
) -> list[tuple[str, PlannerTreeOutput]]:
    result: list[tuple[str, PlannerTreeOutput]] = []
    for tree in previous.trees:
        replacement = selected.get(tree.tree_id)
        if replacement is None:
            result.append(
                (
                    tree.tree_id,
                    PlannerTreeOutput(
                        position=tree.position,
                        species=tree.species,
                        evidence_summary=tree.evidence_summary,
                    ),
                )
            )
            continue
        result.append(
            (
                tree.tree_id,
                PlannerTreeOutput(
                    position=replacement.candidate.position,
                    species=replacement.species,
                    evidence_summary=replacement.evidence_summary,
                ),
            )
        )
    return result


def _minimum_layout_cost(
    *,
    accepted: tuple[ProposedTree, ...],
    selected: dict[str, _ReplacementChoice],
    candidate_species: tuple[TreeSpecies, ...],
    request: NormalizedPlanningRequest,
    tree_costs: Mapping[TreeSpecies, float],
) -> float:
    accepted_cost = sum(tree_costs[tree.species] for tree in accepted)
    selected_minimum = sum(
        tree_costs[_cheapest_species(_eligible_species(item.candidate, request), tree_costs)]
        for item in selected.values()
    )
    candidate_minimum = tree_costs[_cheapest_species(candidate_species, tree_costs)]
    return accepted_cost + selected_minimum + candidate_minimum


def _normalize_replacement_budget(
    revised_choices: list[tuple[str, PlannerTreeOutput]],
    *,
    selected: dict[str, _ReplacementChoice],
    accepted_tree_ids: set[str],
    request: NormalizedPlanningRequest,
    tree_costs: Mapping[TreeSpecies, float],
) -> float | None:
    accepted_cost = sum(
        tree_costs[choice.species]
        for tree_id, choice in revised_choices
        if tree_id in accepted_tree_ids
    )
    replacement_minimum = 0.0
    for replacement in selected.values():
        eligible = _eligible_species(replacement.candidate, request)
        replacement_minimum += tree_costs[_cheapest_species(eligible, tree_costs)]
    if accepted_cost + replacement_minimum > request.budget_units:
        return None
    total_cost = sum(tree_costs[choice.species] for _, choice in revised_choices)
    if total_cost <= request.budget_units:
        return total_cost
    for tree_id, replacement in sorted(selected.items(), key=lambda item: item[1].rank):
        eligible = _eligible_species(replacement.candidate, request)
        cheapest = _cheapest_species(eligible, tree_costs)
        if replacement.species == cheapest:
            continue
        total_cost -= tree_costs[replacement.species] - tree_costs[cheapest]
        replacement.species = cheapest
        for index, (candidate_tree_id, choice) in enumerate(revised_choices):
            if candidate_tree_id == tree_id:
                revised_choices[index] = (
                    candidate_tree_id,
                    choice.model_copy(update={"species": cheapest}),
                )
                break
        if total_cost <= request.budget_units:
            return total_cost
    return None


def _eligible_species(
    candidate: CandidateCell,
    request: NormalizedPlanningRequest,
) -> tuple[TreeSpecies, ...]:
    eligible = tuple(
        species for species in request.allowed_species if species in candidate.allowed_species
    )
    if not eligible:
        raise RuntimeError("candidate has no request-allowed species")
    return eligible


def _cheapest_species(
    species: tuple[TreeSpecies, ...],
    tree_costs: Mapping[TreeSpecies, float],
) -> TreeSpecies:
    return min(species, key=lambda item: (tree_costs[item], item.value))


def _record(
    *,
    previous: PlannerProposal,
    correction: CorrectionRequest,
    revised_proposal_id: str,
    accepted: tuple[ProposedTree, ...],
    discarded: list[DiscardedRevisionReplacement],
    selected: dict[str, _ReplacementChoice],
    final_tree_count: int,
    final_cost: float,
    status: Literal["completed", "infeasible"],
    reason_codes: tuple[str, ...] = (),
) -> PlannerRevisionMergeRecord:
    return PlannerRevisionMergeRecord(
        correction_request_id=correction.correction_request_id,
        previous_proposal_id=previous.proposal_id,
        revised_proposal_id=revised_proposal_id,
        revision=previous.revision + 1,
        accepted_tree_ids=tuple(tree.tree_id for tree in accepted),
        rejected_tree_ids=correction.rejected_tree_ids,
        discarded_replacements=tuple(discarded),
        selected_replacements=tuple(
            SelectedRevisionReplacement(
                rejected_tree_id=tree_id,
                candidate_id=item.candidate.candidate_id,
                position=item.candidate.position,
                species=item.species,
                rank=item.rank,
                source=item.source,
            )
            for tree_id, item in selected.items()
        ),
        final_tree_count=final_tree_count,
        final_total_cost_units=final_cost,
        status=status,
        reason_codes=reason_codes,
    )
