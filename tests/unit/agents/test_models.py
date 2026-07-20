"""AGT-P5 model validation and demo-provider contracts."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    MetricComparison,
    NormalizedPlanningRequest,
    PlannerProposal,
    PlannerProposalOutput,
    PlannerTreeOutput,
    ProposedTree,
)
from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.domain import GridPosition, TreeSpecies


def _tree(tree_id: str, row: int, col: int) -> ProposedTree:
    return ProposedTree(
        tree_id=tree_id,
        position=GridPosition(row=row, col=col),
        species=TreeSpecies.SMALL,
        expected_cost_units=2500,
        source_candidate_id=f"candidate-{tree_id}",
        evidence_summary="Synthetische Kandidatenevidenz.",
    )


def _planner_output() -> PlannerProposalOutput:
    return PlannerProposalOutput(
        trees=(
            PlannerTreeOutput(
                position=GridPosition(row=8, col=18),
                species=TreeSpecies.SMALL,
                evidence_summary="Synthetische Kandidatenevidenz.",
            ),
            PlannerTreeOutput(
                position=GridPosition(row=14, col=42),
                species=TreeSpecies.MEDIUM,
                evidence_summary="Räumlich verteilter synthetischer Standort.",
            ),
        ),
        evidence_summary="Zwei fachliche Planner-Entscheidungen.",
        assumptions=("Keine reale Planung.",),
    )


@pytest.mark.unit
def test_agent_models_reject_duplicates_and_nonfinite_values() -> None:
    trees = (_tree("a", 8, 18), _tree("b", 8, 18))
    with pytest.raises(ValidationError, match="duplicate tree positions"):
        PlannerProposal(
            proposal_id="duplicate",
            revision=0,
            scenario_id="demo-city-square-v1",
            positions=tuple(tree.position for tree in trees),
            tree_species=tuple(tree.species for tree in trees),
            trees=trees,
            expected_total_cost=5000,
            evidence_summary="Evidenz.",
            source_candidate_ids=("a", "b"),
        )
    with pytest.raises(ValidationError):
        MetricComparison(
            metric_name="p95",
            baseline_value=float("nan"),
            layout_value=1,
            difference=1,
            unit="°C",
            evidence_reference="tool",
        )


@pytest.mark.unit
def test_planner_llm_output_excludes_fixed_workflow_and_application_fields() -> None:
    fields = PlannerProposalOutput.model_fields
    assert set(fields) == {"trees", "evidence_summary", "assumptions"}
    assert "next_requested_action" not in PlannerProposalOutput.model_json_schema()["properties"]

    payload = _planner_output().model_dump(mode="json")
    payload["next_requested_action"] = "audit"
    with pytest.raises(ValidationError) as captured:
        PlannerProposalOutput.model_validate(payload)
    assert captured.value.errors(include_url=False)[0]["type"] == "extra_forbidden"


@pytest.mark.unit
def test_planner_domain_enrichment_uses_only_authoritative_values() -> None:
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Plane zwei synthetische Bäume.",
        tree_count=2,
        budget_units=10_000,
        allowed_species=(TreeSpecies.SMALL, TreeSpecies.MEDIUM),
    )
    proposal = PlannerProposal.from_output(
        _planner_output(),
        original_request=request,
        loaded_scenario_id="demo-city-square-v1",
        revision_number=0,
        proposal_id="application-proposal",
        candidate_ids_by_position={
            (8, 18): "actual-tool-candidate-1",
            (14, 42): "actual-tool-candidate-2",
        },
        tree_costs={
            TreeSpecies.SMALL: 2_500,
            TreeSpecies.MEDIUM: 4_000,
            TreeSpecies.LARGE: 6_000,
        },
        tree_ids=("application-tree-1", "application-tree-2"),
    )

    assert proposal.scenario_id == "demo-city-square-v1"
    assert proposal.revision == 0
    assert proposal.proposal_id == "application-proposal"
    assert tuple(tree.tree_id for tree in proposal.trees) == (
        "application-tree-1",
        "application-tree-2",
    )
    assert proposal.source_candidate_ids == (
        "actual-tool-candidate-1",
        "actual-tool-candidate-2",
    )
    assert proposal.expected_total_cost == 6_500
    assert proposal.positions == tuple(tree.position for tree in proposal.trees)
    assert proposal.tree_species == tuple(tree.species for tree in proposal.trees)
    assert proposal.next_requested_action == "audit"

    strict_payload = proposal.model_dump(mode="json")
    strict_payload["next_requested_action"] = "no_action"
    with pytest.raises(ValidationError, match="Input should be 'audit'"):
        PlannerProposal.model_validate(strict_payload)


@pytest.mark.unit
def test_planner_enrichment_rejects_request_constraint_mismatches() -> None:
    wrong_count_request = NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Plane drei synthetische Bäume.",
        tree_count=3,
        budget_units=20_000,
    )
    with pytest.raises(ValueError, match="authoritative request"):
        PlannerProposal.from_output(
            _planner_output(),
            original_request=wrong_count_request,
            loaded_scenario_id="demo-city-square-v1",
            revision_number=0,
            proposal_id="application-proposal",
            candidate_ids_by_position={},
            tree_costs={
                TreeSpecies.SMALL: 2_500,
                TreeSpecies.MEDIUM: 4_000,
                TreeSpecies.LARGE: 6_000,
            },
        )


@pytest.mark.unit
def test_scripted_revision_changes_only_the_two_rejected_positions() -> None:
    provider = ScriptedDecisionProvider(Path("data/demo/agent_aha_case.json"))
    first = provider.proposal(guided=True)
    second = provider.proposal(guided=True, corrected=True)
    changed = {
        left.tree_id
        for left, right in zip(first.trees, second.trees, strict=True)
        if left.position != right.position or left.species != right.species
    }
    assert changed == {"added-02", "added-03"}
    assert provider.provider_name == "scripted_demo"
