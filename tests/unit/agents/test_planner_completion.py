"""AGT-021 deterministic Planner completion from real ranked MCP candidates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from urban_green_digital_twin.agents.models import (
    AgentProvider,
    NormalizedPlanningRequest,
    PlannerProposalOutput,
    PlannerTreeOutput,
)
from urban_green_digital_twin.agents.planner_completion import complete_planner_output
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder
from urban_green_digital_twin.agents.workflow import AgentWorkflowService
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition
from urban_green_digital_twin.events import EventType
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse
from urban_green_digital_twin.optimization.models import (
    CandidateCell,
    CandidateScore,
    OptimizationConfig,
)

TREE_COSTS = OptimizationConfig().tree_costs


def _candidate(
    rank: int,
    *,
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies),
) -> CandidateCell:
    return CandidateCell(
        candidate_id=f"actual-candidate-{rank}",
        position=GridPosition(row=rank, col=rank + 10),
        allowed_species=allowed_species,
        score=CandidateScore(
            local_temperature=0.8,
            heat_island_proximity=0.7,
            important_path_proximity=0.6,
            unshaded_potential=0.9,
            spatial_distribution=0.5,
            canopy_influence=0.4,
            total=max(0.1, 1.0 - rank / 100),
        ),
        local_temperature_c=50.0 - rank / 10,
        distance_to_important_path_m=float(rank),
        existing_shadow_fraction=0.1,
    )


def _output(
    ranks: tuple[int, ...],
    *,
    species: TreeSpecies = TreeSpecies.SMALL,
    extra_positions: tuple[GridPosition, ...] = (),
) -> PlannerProposalOutput:
    trees = [
        PlannerTreeOutput(
            position=_candidate(rank).position,
            species=species,
            evidence_summary=f"Model choice {rank}.",
        )
        for rank in ranks
    ]
    trees.extend(
        PlannerTreeOutput(
            position=position,
            species=species,
            evidence_summary="Invalid or duplicate model choice.",
        )
        for position in extra_positions
    )
    return PlannerProposalOutput(
        trees=tuple(trees),
        evidence_summary="Synthetic model proposal.",
        assumptions=("Offline test.",),
    )


def _request(
    *,
    tree_count: int = 6,
    budget_units: float = 30_000,
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies),
) -> NormalizedPlanningRequest:
    return NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Synthetic deterministic completion test.",
        tree_count=tree_count,
        budget_units=budget_units,
        allowed_species=allowed_species,
    )


def _complete(
    output: PlannerProposalOutput,
    *,
    request: NormalizedPlanningRequest | None = None,
    candidates: tuple[CandidateCell, ...] | None = None,
):
    return complete_planner_output(
        output,
        original_request=request or _request(),
        ranked_candidates=candidates or tuple(_candidate(rank) for rank in range(1, 9)),
        tree_costs=TREE_COSTS,
        proposal_id="planner-completion-test",
        revision_number=0,
    )


@pytest.mark.unit
def test_agt_021_five_model_trees_receive_highest_ranked_unused_candidate() -> None:
    result = _complete(_output((2, 3, 4, 5, 6)))

    assert len(result.output.trees) == 6
    assert result.output.trees[-1].position == _candidate(1).position
    assert result.record.supplemented_candidates[0].candidate_id == "actual-candidate-1"
    assert result.record.supplemented_candidates[0].rank == 1
    assert len({tree.position for tree in result.output.trees}) == 6
    assert set(result.record.final_candidate_ids) <= {
        f"actual-candidate-{rank}" for rank in range(1, 9)
    }


@pytest.mark.unit
def test_branch_insufficient_spatial_candidates_is_infeasible_request() -> None:
    candidates = tuple(_candidate(rank) for rank in range(1, 6))

    with pytest.raises(RuntimeError, match="INFEASIBLE_REQUEST"):
        _complete(
            _output((1, 2, 3, 4, 5)),
            candidates=candidates,
        )


@pytest.mark.unit
def test_agt_021_six_valid_model_trees_remain_unchanged() -> None:
    output = _output((6, 5, 4, 3, 2, 1), species=TreeSpecies.MEDIUM)

    result = _complete(output)

    assert result.output == output
    assert not result.record.changed
    assert result.record.valid_model_position_count == 6
    assert result.record.supplemented_candidates == ()
    assert result.record.removed_excess_candidates == ()


@pytest.mark.unit
def test_agt_021_seven_valid_trees_are_limited_by_actual_candidate_rank() -> None:
    result = _complete(_output((7, 6, 5, 4, 3, 2, 1)))

    assert [tree.position for tree in result.output.trees] == [
        _candidate(rank).position for rank in range(1, 7)
    ]
    assert tuple(item.candidate_id for item in result.record.removed_excess_candidates) == (
        "actual-candidate-7",
    )


@pytest.mark.unit
def test_agt_021_invalid_and_duplicate_positions_are_removed_and_replaced() -> None:
    duplicate = _candidate(2).position
    invalid = GridPosition(row=50, col=50)
    output = _output((2, 3, 4, 5), extra_positions=(duplicate, invalid))

    result = _complete(output)

    assert len(result.output.trees) == 6
    assert duplicate in result.record.removed_duplicate_positions
    assert invalid in result.record.removed_invalid_positions
    assert [item.candidate_id for item in result.record.supplemented_candidates] == [
        "actual-candidate-1",
        "actual-candidate-6",
    ]
    assert len({tree.position for tree in result.output.trees}) == 6


@pytest.mark.unit
def test_agt_021_species_and_costs_are_normalized_deterministically() -> None:
    request = _request(
        budget_units=30_000,
        allowed_species=(TreeSpecies.SMALL, TreeSpecies.MEDIUM),
    )
    output = _output((1, 2, 3, 4, 5, 6), species=TreeSpecies.LARGE)

    result = _complete(output, request=request)

    assert {tree.species for tree in result.output.trees} == {TreeSpecies.SMALL}
    assert all(item.reason == "not_allowed" for item in result.record.species_adjustments)
    assert result.record.final_total_cost_units == 15_000
    assert result.record.final_total_cost_units <= request.budget_units

    budget_result = _complete(
        _output((1, 2, 3, 4, 5, 6), species=TreeSpecies.LARGE),
        request=_request(budget_units=30_000),
    )
    assert budget_result.record.final_total_cost_units == 29_000
    assert [item.reason for item in budget_result.record.species_adjustments] == [
        "budget",
        "budget",
    ]


@pytest.mark.unit
def test_agt_021_infeasible_budget_fails_without_silent_rule_violation() -> None:
    request = _request(
        budget_units=10_000,
        allowed_species=(TreeSpecies.SMALL,),
    )
    candidates = tuple(
        _candidate(rank, allowed_species=(TreeSpecies.SMALL,)) for rank in range(1, 7)
    )

    with pytest.raises(RuntimeError, match="PLANNER_BUDGET_INFEASIBLE"):
        _complete(
            _output((1, 2, 3, 4, 5), species=TreeSpecies.SMALL),
            request=request,
            candidates=candidates,
        )


class _AcceptingAuditGateway:
    def __init__(self) -> None:
        self.records: list[SimpleNamespace] = []
        self.calls: list[str] = []

    async def call(self, role, tool_name, request, *, phase):
        del role, request, phase
        self.calls.append(tool_name)
        self.records.append(SimpleNamespace(call_id="audit-after-completion"))
        return ToolResponse(
            tool_name=tool_name,
            ok=True,
            data={"valid": True, "violations": []},
            duration_ms=1,
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_021_shared_completion_is_visible_and_audited(tmp_path: Path) -> None:
    recorder = WorkflowEventRecorder(
        "completion-run",
        tmp_path,
        AgentProvider.SCRIPTED_DEMO,
        "completion-session",
        "completion-invocation",
        terminal=False,
    )
    service = AgentWorkflowService(
        request=_request(),
        provider=ScriptedDecisionProvider(),
        settings=Settings(_env_file=None),
        recorder=recorder,
        output=tmp_path,
    )
    service.loaded_scenario_id = "demo-city-square-v1"
    service.planner_ranked_candidates = tuple(_candidate(rank) for rank in range(1, 9))
    service.planner_candidate_ids_by_position = {
        (candidate.position.row, candidate.position.col): candidate.candidate_id
        for candidate in service.planner_ranked_candidates
    }

    proposal = service._complete_planner_output(
        _output((2, 3, 4, 5, 6)),
        revision_number=0,
    )

    assert len(proposal.trees) == 6
    assert proposal.revision == 0
    assert proposal.next_requested_action == "audit"
    artifact = [
        json.loads(line)
        for line in (tmp_path / "planner_completion.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert artifact[0]["supplemented_candidates"][0]["candidate_id"] == "actual-candidate-1"
    completion_event = next(
        event for event in recorder.events if event.event_type is EventType.DECISION_RECORDED
    )
    assert completion_event.metadata["supplemented_candidates"][0]["rank"] == 1

    gateway = _AcceptingAuditGateway()
    service.gateway = gateway
    audit = await service._audit(proposal)

    assert audit.approved
    assert gateway.calls == ["validate_tree_layout"]
