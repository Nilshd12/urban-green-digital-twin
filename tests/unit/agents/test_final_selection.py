"""Offline contracts for the authoritative final layout selection."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    CoordinatorFinalAssessmentOutput,
    CoordinatorFinalDecision,
    InvalidAgentOutputDiagnostic,
    LayoutSelectionCandidate,
    MetricComparison,
    SimulationMetricMetadata,
)
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.workflow import _select_best_audited_layout
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.domain.models import GridPosition, TreePlacement


def _metric(value: float, reference: str) -> MetricComparison:
    return MetricComparison(
        metric_name="mean_surface_temperature_12_18",
        baseline_value=41.0,
        layout_value=value,
        difference=value - 41.0,
        unit="K",
        evidence_reference=reference,
    )


def _candidate(
    layout_id: str,
    *,
    source: str,
    approved: bool,
    score: float | None,
    metric_value: float = 40.0,
) -> LayoutSelectionCandidate:
    return LayoutSelectionCandidate(
        layout_id=layout_id,
        source=source,
        trees=(
            TreePlacement(
                tree_id=f"{source}-tree",
                position=GridPosition(row=8, col=18),
                species=TreeSpecies.SMALL,
            ),
        ),
        cost_units=2500,
        audit_approved=approved,
        audit_tool_reference=f"audit-{source}",
        objective_score=score,
        raw_metrics=({"mean_surface_temperature_12_18_c": metric_value} if approved else {}),
        metric_metadata=(
            SimulationMetricMetadata(
                modeled_quantity="modeled_urban_surface_temperature",
                time_series=(),
            )
            if approved
            else None
        ),
        metric_comparisons=((_metric(metric_value, f"metric-{source}"),) if approved else ()),
        data_sources=((f"audit-{source}", f"metric-{source}") if approved else ()),
    )


def _assessment() -> CoordinatorFinalAssessmentOutput:
    return CoordinatorFinalAssessmentOutput(
        decision_summary="Die autoritativ ausgewählte Variante ist nachvollziehbar.",
        accepted_trade_offs=("Die räumliche Wirkung bleibt synthetisch begrenzt.",),
        unresolved_limitations=("Keine reale stadtklimatische Planung.",),
        recommendation_summary="Die Variante eignet sich für die Demonstration.",
    )


@pytest.mark.unit
def test_unaudited_optimizer_can_never_beat_approved_planner() -> None:
    planner = _candidate("planner-approved", source="planner", approved=True, score=0.2)
    optimizer = _candidate("optimizer-unaudited", source="optimizer", approved=False, score=None)

    selected = _select_best_audited_layout((planner, optimizer))

    assert selected is planner


@pytest.mark.unit
def test_audited_optimizer_with_higher_objective_score_is_selected() -> None:
    planner = _candidate("planner-approved", source="planner", approved=True, score=0.2)
    optimizer = _candidate("optimizer-approved", source="optimizer", approved=True, score=0.3)

    selected = _select_best_audited_layout((planner, optimizer))

    assert selected is optimizer


@pytest.mark.unit
def test_no_audited_layout_fails_without_approval() -> None:
    optimizer = _candidate("optimizer-rejected", source="optimizer", approved=False, score=None)

    with pytest.raises(RuntimeError, match="NO_AUDITED_LAYOUT"):
        _select_best_audited_layout((optimizer,))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selected_layout_id", "injected-layout"),
        ("approved", True),
        ("decisive_metrics", []),
        ("data_sources", []),
        ("final_next_action", "load_baseline_and_plan"),
        ("layout_score", 1.0),
    ],
)
def test_final_llm_schema_rejects_authoritative_fields(
    field: str,
    value: object,
) -> None:
    payload = _assessment().model_dump(mode="json")
    payload[field] = value

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CoordinatorFinalAssessmentOutput.model_validate(payload)


@pytest.mark.unit
def test_final_decision_uses_only_selected_candidate_control_and_metric_values() -> None:
    selected = _candidate(
        "application-selected",
        source="optimizer",
        approved=True,
        score=0.3,
        metric_value=39.5,
    )

    decision = CoordinatorFinalDecision.from_output(
        _assessment(),
        selected_layout=selected,
    )

    assert decision.selected_layout_id == "application-selected"
    assert decision.approved is True
    assert decision.decisive_metrics == selected.metric_comparisons
    assert decision.data_sources == selected.data_sources
    assert decision.final_next_action == "completed"
    assert "load_baseline_and_plan" not in decision.model_dump_json()


@pytest.mark.unit
def test_final_narrative_rejects_ids_numbers_and_workflow_actions() -> None:
    for replacement in (
        "Wähle layout_id aus.",
        "Der Score ist 0.3.",
        "Als Nächstes load_baseline_and_plan.",
    ):
        payload = _assessment().model_dump(mode="json")
        payload["recommendation_summary"] = replacement
        with pytest.raises(ValidationError):
            CoordinatorFinalAssessmentOutput.model_validate(payload)


@pytest.mark.unit
def test_final_repair_prompt_requires_complete_toolless_narrative_object() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role="coordinator",
        model_name="gemini-offline-test",
        expected_schema="CoordinatorFinalAssessmentOutput",
        error_types=("extra_forbidden",),
        field_paths=("$.selected_layout_id",),
        invalid_value_summaries={"$.selected_layout_id": "injected-layout"},
        response_preview="redacted",
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )

    prompt = LiveDecisionProvider._repair_prompt("Final narrative task.", diagnostic)

    assert "complete CoordinatorFinalAssessmentOutput JSON object" in prompt
    assert "decision_summary" in prompt
    assert "accepted_trade_offs" in prompt
    assert "unresolved_limitations" in prompt
    assert "recommendation_summary" in prompt
    assert "Do not call domain tools" in prompt
    assert "layout IDs" in prompt
    assert "workflow actions" in prompt
