"""AGT-024 narrative-only Auditor LLM boundary and authoritative audit merge."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    AuditorAssessmentOutput,
    AuditorOutput,
    AuditReport,
    CorrectionRequest,
    InvalidAgentOutputDiagnostic,
    PlannerProposal,
    ProposedTree,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.workflow import _auditor_output_from_tool
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition


def _proposal() -> PlannerProposal:
    trees = (
        ProposedTree(
            tree_id="planned-01",
            position=GridPosition(row=20, col=3),
            species=TreeSpecies.LARGE,
            expected_cost_units=6_000,
            source_candidate_id="candidate-20-03",
            evidence_summary="Synthetische Kandidatenevidenz.",
        ),
        ProposedTree(
            tree_id="planned-02",
            position=GridPosition(row=23, col=5),
            species=TreeSpecies.SMALL,
            expected_cost_units=2_500,
            source_candidate_id="candidate-23-05",
            evidence_summary="Synthetische Kandidatenevidenz.",
        ),
    )
    return PlannerProposal(
        proposal_id="planner-authoritative",
        revision=1,
        scenario_id="demo-city-square-v1",
        positions=tuple(tree.position for tree in trees),
        tree_species=tuple(tree.species for tree in trees),
        trees=trees,
        expected_total_cost=8_500,
        evidence_summary="Synthetischer vollständiger Vorschlag.",
        source_candidate_ids=tuple(tree.source_candidate_id for tree in trees),
    )


def _assessment() -> AuditorAssessmentOutput:
    return AuditorAssessmentOutput(
        assessment_summary="Das deterministische Audit ist nachvollziehbar.",
        evidence_summary="Die Bewertung beruht ausschließlich auf dem Validierungswerkzeug.",
        assumptions=("Synthetische Demonstration.",),
    )


def _approved() -> AuditorOutput:
    return _auditor_output_from_tool(
        _proposal(),
        {"valid": True, "violations": []},
        "tool-call-approved",
    )


def _rejected() -> AuditorOutput:
    return _auditor_output_from_tool(
        _proposal(),
        {
            "valid": False,
            "violations": [
                {
                    "code": "NEW_TREE_CLEARANCE",
                    "tree_id": "planned-02",
                    "position": {"row": 23, "col": 5},
                    "description_de": "Der Mindestabstand ist unterschritten.",
                    "measured_value": 4,
                    "allowed_limit": 6,
                    "unit": "m",
                    "correction_de": "Baum verschieben.",
                }
            ],
        },
        "tool-call-rejected",
    )


@pytest.mark.unit
def test_agt_024_approved_audit_has_no_correction_request() -> None:
    audit = _approved()

    assert audit.approved
    assert audit.violations == ()
    assert audit.rejected_positions == ()
    assert audit.correction_request is None


@pytest.mark.unit
def test_agt_024_approved_audit_uses_real_proposal_id_and_tool_reference() -> None:
    audit = _approved()

    assert audit.proposal_id == _proposal().proposal_id
    assert audit.tool_result_reference == "tool-call-approved"


@pytest.mark.unit
def test_agt_024_approved_audit_accepts_all_current_proposal_positions() -> None:
    audit = _approved()

    assert audit.accepted_positions == _proposal().positions


@pytest.mark.unit
def test_agt_024_approved_audit_routes_to_existing_climate_analysis_step() -> None:
    assert _approved().next_action == "climate_analysis"


@pytest.mark.unit
def test_agt_024_approved_audit_with_correction_request_is_rejected() -> None:
    payload = _approved().model_dump(mode="json")
    payload["correction_request"] = {
        "correction_request_id": "CR-002",
        "proposal_id": _proposal().proposal_id,
        "rejected_tree_ids": ["planned-02"],
        "violation_codes": ["NEW_TREE_CLEARANCE"],
        "instruction": "Baum verschieben.",
        "next_action": "revise_rejected_positions",
    }

    with pytest.raises(ValidationError, match="approved audit cannot contain"):
        AuditorOutput.model_validate(payload)


@pytest.mark.unit
def test_agt_024_rejected_audit_builds_complete_authoritative_correction() -> None:
    audit = _rejected()

    assert not audit.approved
    assert audit.correction_request is not None
    assert audit.correction_request.correction_request_id == "CR-002"
    assert audit.correction_request.proposal_id == _proposal().proposal_id
    assert audit.correction_request.instruction


@pytest.mark.unit
def test_agt_024_rejected_audit_sets_exact_revision_action() -> None:
    audit = _rejected()

    assert audit.next_action == "revise_rejected_positions"
    assert audit.correction_request is not None
    assert audit.correction_request.next_action == "revise_rejected_positions"


@pytest.mark.unit
def test_agt_024_rejected_ids_and_codes_come_from_tool_findings() -> None:
    audit = _rejected()
    assert audit.correction_request is not None

    assert audit.correction_request.rejected_tree_ids == ("planned-02",)
    assert audit.correction_request.violation_codes == ("NEW_TREE_CLEARANCE",)
    assert audit.rejected_positions == (GridPosition(row=23, col=5),)


@pytest.mark.unit
@pytest.mark.parametrize("placeholder", ["none", "null", "n/a"])
def test_agt_024_placeholders_are_rejected_for_ids(
    placeholder: str,
) -> None:
    with pytest.raises(ValidationError, match="must not be a placeholder"):
        CorrectionRequest(
            correction_request_id=placeholder,
            proposal_id="planner-authoritative",
            rejected_tree_ids=("planned-02",),
            violation_codes=("NEW_TREE_CLEARANCE",),
            instruction="Baum verschieben.",
        )

    payload = _approved().model_dump(mode="json")
    payload["proposal_id"] = placeholder
    with pytest.raises(ValidationError, match="must not be a placeholder"):
        AuditorOutput.model_validate(payload)


@pytest.mark.unit
@pytest.mark.parametrize("placeholder", ["none", "null", "n/a"])
def test_agt_024_placeholder_is_rejected_for_workflow_action(
    placeholder: str,
) -> None:
    payload = _approved().model_dump(mode="json")
    payload["next_action"] = placeholder

    with pytest.raises(ValidationError) as captured:
        AuditorOutput.model_validate(payload)

    assert captured.value.errors(include_url=False)[0]["type"] == "literal_error"


@pytest.mark.unit
def test_agt_024_llm_schema_contains_no_authoritative_audit_fields() -> None:
    assert set(AuditorAssessmentOutput.model_fields) == {
        "assessment_summary",
        "evidence_summary",
        "assumptions",
    }
    payload = _assessment().model_dump(mode="json")
    payload["approved"] = True

    with pytest.raises(ValidationError) as captured:
        AuditorAssessmentOutput.model_validate(payload)

    assert captured.value.errors(include_url=False)[0]["type"] == "extra_forbidden"


@pytest.mark.unit
def test_agt_024_audit_report_merges_narrative_with_authoritative_data() -> None:
    supplied = datetime(2026, 7, 17, 17, 0, tzinfo=UTC)

    report = AuditReport.from_output(
        _assessment(),
        authoritative_output=_approved(),
        validation_timestamp=supplied,
    )

    assert report.proposal_id == _proposal().proposal_id
    assert report.approved
    assert report.correction_request is None
    assert report.next_action == "climate_analysis"
    assert report.assessment_summary == _assessment().assessment_summary
    assert report.validation_timestamp == supplied


@pytest.mark.unit
def test_agt_024_repair_prompt_requires_only_complete_assessment_schema() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="auditor",
        model_name="gemini-offline-test",
        expected_schema="AuditorAssessmentOutput",
        error_types=("extra_forbidden",),
        field_paths=("$.approved",),
        invalid_value_summaries={"$.approved": "true"},
        response_preview='{"approved": true}',
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )

    prompt = LiveDecisionProvider._repair_prompt("Original audit task.", diagnostic)

    assert "complete AuditorAssessmentOutput JSON object" in prompt
    assert "only assessment_summary, evidence_summary and assumptions" in prompt
    assert "Do not return proposal IDs, approval flags" in prompt
    assert "'none', 'null' or 'n/a'" in prompt
