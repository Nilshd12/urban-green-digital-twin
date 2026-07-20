"""AGT-022 deterministic merge of partial Planner revisions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    AgentProvider,
    AuditFinding,
    AuditReport,
    CorrectionRequest,
    NormalizedPlanningRequest,
    PlannerProposal,
    PlannerReplacementOutput,
    PlannerRevisionOutput,
    ProposedTree,
)
from urban_green_digital_twin.agents.planner_revision import (
    InfeasibleRevisionError,
    merge_planner_revision,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.agents.runtime import WorkflowEventRecorder
from urban_green_digital_twin.agents.workflow import (
    AgentWorkflowService,
    _auditor_output_from_tool,
)
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition
from urban_green_digital_twin.events import EventStatus, EventType
from urban_green_digital_twin.mcp.tool_schemas import ToolResponse
from urban_green_digital_twin.optimization.models import (
    CandidateCell,
    CandidateScore,
    OptimizationConfig,
)

TREE_COSTS = OptimizationConfig().tree_costs
ACCEPTED_POSITIONS = (
    (20, 3, TreeSpecies.LARGE),
    (20, 39, TreeSpecies.LARGE),
    (11, 27, TreeSpecies.MEDIUM),
    (20, 8, TreeSpecies.SMALL),
    (11, 21, TreeSpecies.SMALL),
)
REJECTED_POSITION = (20, 5, TreeSpecies.SMALL)


def _candidate(
    candidate_id: str,
    row: int,
    col: int,
    *,
    allowed_species: tuple[TreeSpecies, ...] = tuple(TreeSpecies),
) -> CandidateCell:
    return CandidateCell(
        candidate_id=candidate_id,
        position=GridPosition(row=row, col=col),
        allowed_species=allowed_species,
        score=CandidateScore(
            local_temperature=0.8,
            heat_island_proximity=0.7,
            important_path_proximity=0.6,
            unshaded_potential=0.9,
            spatial_distribution=0.5,
            canopy_influence=0.4,
            total=0.7,
        ),
        local_temperature_c=50.0,
        distance_to_important_path_m=4.0,
        existing_shadow_fraction=0.1,
    )


def _ranked_candidates() -> tuple[CandidateCell, ...]:
    return (
        _candidate("candidate-occupied", 20, 3),
        _candidate("candidate-rejected-old", 20, 5),
        _candidate("candidate-too-close", 20, 6),
        _candidate("candidate-best-free", 23, 5),
        _candidate("candidate-second-free", 27, 12),
        _candidate("candidate-p2", 20, 39),
        _candidate("candidate-p3", 11, 27),
        _candidate("candidate-p4", 20, 8),
        _candidate("candidate-p5", 11, 21),
    )


def _request(*, budget_units: float = 30_000) -> NormalizedPlanningRequest:
    return NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Synthetic revision regression.",
        tree_count=6,
        budget_units=budget_units,
    )


def _previous() -> PlannerProposal:
    source_ids = (
        "candidate-occupied",
        "candidate-p2",
        "candidate-p3",
        "candidate-p4",
        "candidate-p5",
        "candidate-rejected-old",
    )
    choices = (*ACCEPTED_POSITIONS, REJECTED_POSITION)
    trees = tuple(
        ProposedTree(
            tree_id=f"planned-{index:02d}",
            position=GridPosition(row=row, col=col),
            species=species,
            expected_cost_units=TREE_COSTS[species],
            source_candidate_id=source_id,
            evidence_summary=f"Authoritative previous tree {index}.",
        )
        for index, ((row, col, species), source_id) in enumerate(
            zip(choices, source_ids, strict=True),
            start=1,
        )
    )
    return PlannerProposal(
        proposal_id="planner-before-revision",
        revision=0,
        scenario_id="demo-city-square-v1",
        positions=tuple(tree.position for tree in trees),
        tree_species=tuple(tree.species for tree in trees),
        trees=trees,
        expected_total_cost=sum(tree.expected_cost_units for tree in trees),
        evidence_summary="Complete initial proposal.",
        source_candidate_ids=source_ids,
    )


def _correction() -> CorrectionRequest:
    return CorrectionRequest(
        correction_request_id="CR-001",
        proposal_id="planner-before-revision",
        rejected_tree_ids=("planned-06",),
        violation_codes=("NEW_TREE_CLEARANCE",),
        instruction="Replace only planned-06.",
    )


def _revision_output(row: int, col: int) -> PlannerRevisionOutput:
    return PlannerRevisionOutput(
        correction_request_id="CR-001",
        replacements=(
            PlannerReplacementOutput(
                rejected_tree_id="planned-06",
                position=GridPosition(row=row, col=col),
                species=TreeSpecies.LARGE,
                evidence_summary="Model-proposed replacement.",
            ),
        ),
        evidence_summary="Partial correction.",
        assumptions=("Synthetic offline test.",),
    )


def _merge(
    output: PlannerRevisionOutput,
    *,
    candidates: tuple[CandidateCell, ...] | None = None,
    request: NormalizedPlanningRequest | None = None,
):
    return merge_planner_revision(
        output,
        previous=_previous(),
        correction=_correction(),
        original_request=request or _request(),
        ranked_candidates=candidates or _ranked_candidates(),
        tree_costs=TREE_COSTS,
        cell_size_m=2.0,
        minimum_new_tree_distance_m=6.0,
        revised_proposal_id="planner-after-revision",
    )


@pytest.mark.unit
def test_agt_022_revision_schema_is_partial_and_rejects_a_complete_layout() -> None:
    payload = _revision_output(23, 5).model_dump(mode="json")
    payload["trees"] = []

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PlannerRevisionOutput.model_validate(payload)

    properties = PlannerRevisionOutput.model_json_schema()["properties"]
    assert "replacements" in properties
    assert "trees" not in properties


@pytest.mark.unit
def test_agt_022_five_accepted_trees_are_retained_byte_for_byte() -> None:
    previous = _previous()
    result = _merge(_revision_output(23, 5))

    assert all(
        revised.position == old.position
        and revised.species == old.species
        and revised.evidence_summary == old.evidence_summary
        for revised, old in zip(result.output.trees[:5], previous.trees[:5], strict=True)
    )
    assert result.record.accepted_tree_ids == tuple(tree.tree_id for tree in previous.trees[:5])


@pytest.mark.unit
def test_agt_022_partial_patch_becomes_exact_complete_tree_count() -> None:
    result = _merge(_revision_output(23, 5))

    assert len(result.output.trees) == _request().tree_count == 6
    assert result.record.final_tree_count == 6


@pytest.mark.unit
def test_agt_022_rejected_tree_keeps_stable_id_and_revision_advances() -> None:
    result = _merge(_revision_output(23, 5))

    assert result.tree_ids == tuple(f"planned-{index:02d}" for index in range(1, 7))
    assert result.record.revision == 1
    assert result.record.rejected_tree_ids == ("planned-06",)


@pytest.mark.unit
def test_agt_022_occupied_model_position_is_discarded() -> None:
    result = _merge(_revision_output(20, 3))

    discarded = result.record.discarded_replacements[0]
    assert discarded.rejected_tree_id == "planned-06"
    assert "POSITION_ALREADY_OCCUPIED" in discarded.reason_codes
    assert result.output.trees[-1].position != GridPosition(row=20, col=3)


@pytest.mark.unit
def test_agt_022_rejected_old_position_is_never_reused() -> None:
    result = _merge(_revision_output(20, 5))

    assert "REJECTED_POSITION_REUSED" in result.record.discarded_replacements[0].reason_codes
    assert result.output.trees[-1].position != GridPosition(row=20, col=5)


@pytest.mark.unit
def test_agt_022_ranked_fallback_uses_first_free_distance_compliant_candidate() -> None:
    result = _merge(_revision_output(20, 3))
    selected = result.record.selected_replacements[0]

    assert selected.source == "ranked_fallback"
    assert selected.rank == 4
    assert selected.candidate_id == "candidate-best-free"
    assert selected.position == GridPosition(row=23, col=5)


@pytest.mark.unit
def test_agt_022_final_positions_are_unique_and_minimum_distance_compliant() -> None:
    result = _merge(_revision_output(20, 3))
    positions = [tree.position for tree in result.output.trees]

    assert len(set(positions)) == 6
    for index, left in enumerate(positions):
        for right in positions[index + 1 :]:
            distance_m = math.hypot(left.row - right.row, left.col - right.col) * 2.0
            assert distance_m >= 6.0


@pytest.mark.unit
def test_agt_022_final_cost_uses_central_tree_costs_and_stays_in_budget() -> None:
    result = _merge(_revision_output(23, 5))

    expected = sum(TREE_COSTS[tree.species] for tree in result.output.trees)
    assert result.record.final_total_cost_units == expected
    assert expected <= _request().budget_units


@pytest.mark.unit
def test_agt_022_fallback_skips_candidate_without_financeable_species() -> None:
    candidates = list(_ranked_candidates())
    candidates[3] = _candidate(
        "candidate-unfinanceable-large",
        23,
        5,
        allowed_species=(TreeSpecies.LARGE,),
    )
    candidates[4] = _candidate(
        "candidate-financeable-small",
        27,
        12,
        allowed_species=(TreeSpecies.SMALL,),
    )

    result = _merge(
        _revision_output(20, 3),
        candidates=tuple(candidates),
        request=_request(budget_units=23_500),
    )

    selected = result.record.selected_replacements[0]
    assert selected.candidate_id == "candidate-financeable-small"
    assert selected.rank == 5
    assert selected.species is TreeSpecies.SMALL
    assert result.record.final_total_cost_units == 23_500


@pytest.mark.unit
def test_agt_022_infeasible_revision_records_rejected_id_and_reasons() -> None:
    candidates = _ranked_candidates()[:3]

    with pytest.raises(InfeasibleRevisionError) as captured:
        _merge(_revision_output(20, 3), candidates=candidates)

    record = captured.value.record
    assert record.status == "infeasible"
    assert record.rejected_tree_ids == ("planned-06",)
    assert record.reason_codes == ("NO_FREE_DISTANCE_COMPLIANT_CANDIDATE",)
    assert "planned-06" in str(captured.value)


class _AuditGateway:
    def __init__(self) -> None:
        self.records: list[SimpleNamespace] = []
        self.request: dict[str, Any] | None = None

    async def call(self, role, tool_name, request, *, phase):
        del role, phase
        assert tool_name == "validate_tree_layout"
        self.request = request
        self.records.append(SimpleNamespace(call_id="audit-revised-layout"))
        return ToolResponse(
            tool_name=tool_name,
            ok=True,
            data={"valid": True, "violations": []},
            duration_ms=1,
        )


class _OfflineRevisionProvider(LiveDecisionProvider):
    def __init__(self, output: PlannerRevisionOutput) -> None:
        self.output = output
        self.event_callback = None
        self.llm_call_count = 0
        self.schemas: list[type[Any]] = []
        self.prompts: list[str] = []

    async def decide(
        self,
        role,
        schema,
        prompt,
        *,
        session_id,
        invocation_id,
    ):
        del role, session_id, invocation_id
        self.schemas.append(schema)
        self.prompts.append(prompt)
        return self.output


def _service(
    tmp_path: Path,
    *,
    provider: LiveDecisionProvider,
) -> AgentWorkflowService:
    recorder = WorkflowEventRecorder(
        "revision-run",
        tmp_path,
        AgentProvider.LIVE_GEMINI,
        "revision-session",
        "revision-invocation",
        terminal=False,
    )
    service = AgentWorkflowService(
        request=_request(),
        provider=provider,
        settings=Settings(_env_file=None),
        recorder=recorder,
        output=tmp_path,
    )
    service.loaded_scenario_id = "demo-city-square-v1"
    service.loaded_cell_size_m = 2.0
    service.planner_ranked_candidates = _ranked_candidates()
    service.planner_candidate_ids_by_position = {
        (candidate.position.row, candidate.position.col): candidate.candidate_id
        for candidate in service.planner_ranked_candidates
    }
    return service


def _audit_report() -> AuditReport:
    previous = _previous()
    return AuditReport(
        proposal_id=previous.proposal_id,
        approved=False,
        tool_result_reference="audit-initial",
        violations=(
            AuditFinding(
                code="NEW_TREE_CLEARANCE",
                tree_id="planned-06",
                position=previous.trees[-1].position,
                rule_applied="Measured 4 m; required 6 m.",
                measured_result="4 m",
                correction="Move planned-06.",
            ),
        ),
        accepted_positions=tuple(tree.position for tree in previous.trees[:5]),
        rejected_positions=(previous.trees[-1].position,),
        correction_request=_correction(),
        next_action="revise_rejected_positions",
        assessment_summary="Das Layout verletzt eine harte Abstandsregel.",
        evidence_summary="Der gemessene Abstand beträgt 4 m statt 6 m.",
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_022_shared_revision_uses_partial_schema_and_authoritative_ids(
    tmp_path: Path,
) -> None:
    provider = _OfflineRevisionProvider(_revision_output(20, 3))
    service = _service(tmp_path, provider=provider)

    revision = await service._revision(_previous(), _audit_report())

    assert provider.schemas == [PlannerRevisionOutput]
    assert "PlannerRevisionOutput" in provider.prompts[0]
    assert "accepted_layout" in provider.prompts[0]
    assert "ranked_candidates" in provider.prompts[0]
    assert revision.correction_request_id == "CR-001"
    assert revision.proposal.revision == 1
    assert revision.proposal.trees[-1].tree_id == "planned-06"
    assert revision.proposal.trees[-1].source_candidate_id == "candidate-best-free"
    artifact = [
        json.loads(line)
        for line in (tmp_path / "planner_revision_merge.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert artifact[0]["correction_request_id"] == "CR-001"
    assert artifact[0]["selected_replacements"][0]["source"] == "ranked_fallback"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_022_auditor_receives_complete_revised_layout(tmp_path: Path) -> None:
    provider = _OfflineRevisionProvider(_revision_output(23, 5))
    service = _service(tmp_path, provider=provider)
    proposal = (await service._revision(_previous(), _audit_report())).proposal
    service.provider = ScriptedDecisionProvider()
    gateway = _AuditGateway()
    service.gateway = gateway

    audit = await service._audit(proposal)

    assert audit.approved
    assert gateway.request is not None
    assert len(gateway.request["trees"]) == 6
    assert (
        len(
            {
                (item["position"]["row"], item["position"]["col"])
                for item in gateway.request["trees"]
            }
        )
        == 6
    )


@pytest.mark.unit
def test_agt_022_auditor_correction_id_is_deterministic_and_revision_bound() -> None:
    output = _auditor_output_from_tool(
        _previous(),
        {
            "valid": False,
            "violations": [
                {
                    "code": "NEW_TREE_CLEARANCE",
                    "tree_id": "planned-06",
                    "position": {"row": 20, "col": 5},
                    "description_de": "Measured 4 m; required 6 m.",
                    "measured_value": 4,
                    "allowed_limit": 6,
                    "unit": "m",
                    "correction_de": "Move planned-06.",
                }
            ],
        },
        "audit-tool-call",
    )

    assert output.correction_request is not None
    assert output.correction_request.correction_request_id == "CR-001"
    assert output.correction_request.proposal_id == _previous().proposal_id


@pytest.mark.unit
def test_agt_022_infeasible_service_emits_safe_event_and_jsonl(tmp_path: Path) -> None:
    provider = _OfflineRevisionProvider(_revision_output(20, 3))
    service = _service(tmp_path, provider=provider)
    service.planner_ranked_candidates = _ranked_candidates()[:3]
    service.planner_candidate_ids_by_position = {
        (candidate.position.row, candidate.position.col): candidate.candidate_id
        for candidate in service.planner_ranked_candidates
    }

    with pytest.raises(InfeasibleRevisionError):
        service._merge_planner_revision_output(
            _revision_output(20, 3),
            previous=_previous(),
            correction=_correction(),
        )

    event = service.recorder.events[-1]
    assert event.event_type is EventType.DECISION_RECORDED
    assert event.status is EventStatus.FAILED
    assert event.error is not None
    assert event.error.code == "INFEASIBLE_REVISION"
    record = json.loads(
        (tmp_path / "planner_revision_merge.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["rejected_tree_ids"] == ["planned-06"]
