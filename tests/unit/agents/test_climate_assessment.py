"""Offline contracts for application-owned climate measurements."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    AgentOutputValidationAttempt,
    ClimateAnalysisReport,
    ClimateAssessmentOutput,
    InvalidAgentOutputDiagnostic,
)
from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.agents.providers.live import LiveDecisionProvider
from urban_green_digital_twin.agents.structured_output import InvalidAgentOutputError
from urban_green_digital_twin.agents.workflow import (
    AnalystMetricMismatchError,
    _legacy_analyst_score_mismatch,
    find_analyst_metric_mismatch,
)


def _assessment() -> ClimateAssessmentOutput:
    return ClimateAssessmentOutput.model_validate(
        {
            "assessment_summary": "Das auditierte Layout zeigt eine räumliche Wirkung.",
            "trade_offs": [
                {
                    "topic": "Flächenwirkung",
                    "assessment": "Die Wirkung bleibt auf die synthetische Karte begrenzt.",
                }
            ],
            "recommendation": "Das Layout ist für die Demonstration nachvollziehbar.",
            "evidence_summary": "Die bereitgestellte Evidenz ist vollständig.",
            "assumptions": ["Keine reale stadtklimatische Planung."],
        }
    )


def _tool_results() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    baseline = {
        "mean_surface_temperature_12_18_c": 41.14854049682617,
        "surface_temperature_p95_c": 52.271217346191406,
        "maximum_hot_area_m2": 2888.0,
        "important_path_mean_surface_temperature_12_18_c": 47.614864349365234,
    }
    layout = {
        "mean_surface_temperature_12_18_c": 40.80282974243164,
        "surface_temperature_p95_c": 52.22459030151367,
        "maximum_hot_area_m2": 2740.0,
        "important_path_mean_surface_temperature_12_18_c": 47.47013854980469,
    }
    optimized = {
        "run_id": "reference-run",
        "baseline_metrics": baseline,
        "example_score": 0.2455673449486494,
        "score": 0.2857432090006673,
    }
    simulated = {"metrics": layout}
    evaluated = {"objective": {"total_score": 0.2081667857699924}}
    compared = {
        "definition": "layout_minus_baseline",
        "mean_temperature_k": -0.2628593444824219,
        "p95_temperature_k": -0.046627044677734375,
        "hot_area_m2": -148.0,
        "path_temperature_k": -0.14472579956054688,
    }
    return optimized, simulated, evaluated, compared


@pytest.mark.unit
def test_climate_assessment_schema_contains_only_narrative_fields() -> None:
    assert set(ClimateAssessmentOutput.model_fields) == {
        "assessment_summary",
        "trade_offs",
        "recommendation",
        "evidence_summary",
        "assumptions",
    }
    assert "layout_score" not in ClimateAssessmentOutput.model_json_schema()["properties"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload_update",
    [
        {"layout_score": 0.0},
        {"assessment_summary": "Der Score beträgt 0.0."},
        {"evidence_summary": "Quelle evaluate_tree_layout."},
        {"recommendation": "Nutze proposal_id aus der Evidenz."},
    ],
)
def test_climate_assessment_rejects_metrics_numbers_ids_and_tool_references(
    payload_update: dict[str, object],
) -> None:
    payload = _assessment().model_dump(mode="json")
    payload.update(payload_update)
    with pytest.raises(ValidationError):
        ClimateAssessmentOutput.model_validate(payload)


@pytest.mark.unit
def test_report_factory_copies_every_authoritative_value_without_recalculation() -> None:
    optimized, simulated, evaluated, compared = _tool_results()

    report = ClimateAnalysisReport.from_output(
        _assessment(),
        scenario_id="demo-city-square-v1",
        proposal_id="planner-c07ae5b5b0be",
        optimizer_result=optimized,
        simulation_result=simulated,
        evaluation_result=evaluated,
        comparison_result=compared,
    )

    assert report.scenario_id == "demo-city-square-v1"
    assert report.proposal_id == "planner-c07ae5b5b0be"
    assert report.optimizer_run_id == "reference-run"
    assert report.layout_score == evaluated["objective"]["total_score"]  # type: ignore[index]
    assert report.example_layout_score == optimized["example_score"]
    assert report.optimized_layout_score == optimized["score"]
    assert report.baseline_differences == {
        key: compared[key]
        for key in (
            "mean_temperature_k",
            "p95_temperature_k",
            "hot_area_m2",
            "path_temperature_k",
        )
    }
    assert {
        metric.metric_name: (
            metric.baseline_value,
            metric.layout_value,
            metric.difference,
            metric.unit,
        )
        for metric in report.metrics
    } == {
        "mean_surface_temperature_12_18": (
            41.14854049682617,
            40.80282974243164,
            -0.2628593444824219,
            "K",
        ),
        "surface_temperature_p95": (
            52.271217346191406,
            52.22459030151367,
            -0.046627044677734375,
            "K",
        ),
        "maximum_hot_area": (2888.0, 2740.0, -148.0, "m²"),
        "important_path_mean_temperature": (
            47.614864349365234,
            47.47013854980469,
            -0.14472579956054688,
            "K",
        ),
    }
    for metric in report.metrics:
        assert "optimize_tree_layout:baseline_metrics." in metric.evidence_reference
        assert "simulate_temperature:metrics." in metric.evidence_reference
        assert "compare_scenarios:" in metric.evidence_reference
    assert report.evidence_references == (
        "validate_tree_layout:latest",
        "optimize_tree_layout:reference",
        "simulate_temperature:metrics",
        "evaluate_tree_layout:objective",
        "compare_scenarios:layout_minus_baseline",
    )


@pytest.mark.unit
def test_narrative_output_cannot_change_report_score_or_identifiers() -> None:
    optimized, simulated, evaluated, compared = _tool_results()
    report = ClimateAnalysisReport.from_output(
        _assessment().model_copy(
            update={"recommendation": "Eine andere narrative Empfehlung ist möglich."}
        ),
        scenario_id="application-scenario",
        proposal_id="application-proposal",
        optimizer_result=optimized,
        simulation_result=simulated,
        evaluation_result=evaluated,
        comparison_result=compared,
    )
    assert report.layout_score == 0.2081667857699924
    assert report.scenario_id == "application-scenario"
    assert report.proposal_id == "application-proposal"


@pytest.mark.unit
def test_report_factory_rejects_incomplete_compare_tool_output() -> None:
    optimized, simulated, evaluated, compared = _tool_results()
    del compared["hot_area_m2"]
    with pytest.raises(KeyError, match="hot_area_m2"):
        ClimateAnalysisReport.from_output(
            _assessment(),
            scenario_id="scenario",
            proposal_id="proposal",
            optimizer_result=optimized,
            simulation_result=simulated,
            evaluation_result=evaluated,
            comparison_result=compared,
        )


@pytest.mark.unit
def test_climate_repair_prompt_requires_complete_narrative_object_without_tools() -> None:
    diagnostic = InvalidAgentOutputDiagnostic(
        agent_role=AgentRole.CLIMATE_ANALYST.value,
        model_name="gemini-offline-test",
        expected_schema="ClimateAssessmentOutput",
        error_types=("extra_forbidden",),
        field_paths=("$.layout_score",),
        invalid_value_summaries={"$.layout_score": "0.0"},
        response_preview="redacted",
        validation_attempts=1,
        repair_attempts=0,
        native_output_schema=True,
    )
    prompt = LiveDecisionProvider._repair_prompt("Interpret evidence.", diagnostic)
    assert "complete ClimateAssessmentOutput JSON object" in prompt
    assert "assessment_summary" in prompt
    assert "trade_offs" in prompt
    assert "recommendation" in prompt
    assert "evidence_summary" in prompt
    assert "assumptions" in prompt
    assert "Do not call domain tools" in prompt
    assert "numbers, units, identifiers or tool references" in prompt


@pytest.mark.unit
def test_legacy_layout_score_is_classified_with_safe_exact_values() -> None:
    attempt = AgentOutputValidationAttempt(
        error_types=("extra_forbidden",),
        field_paths=("$.layout_score",),
        invalid_value_summaries={"$.layout_score": "0.0"},
        response_preview="redacted",
    )
    invalid = InvalidAgentOutputError(
        InvalidAgentOutputDiagnostic(
            agent_role=AgentRole.CLIMATE_ANALYST.value,
            model_name="gemini-offline-test",
            expected_schema="ClimateAssessmentOutput",
            error_types=attempt.error_types,
            field_paths=attempt.field_paths,
            invalid_value_summaries=attempt.invalid_value_summaries,
            response_preview=attempt.response_preview,
            validation_attempts=2,
            repair_attempts=1,
            native_output_schema=True,
            initial_validation_error=attempt,
            repair_validation_error=attempt,
        )
    )
    diagnostic = _legacy_analyst_score_mismatch(
        invalid,
        {"objective": {"total_score": 0.2081667857699924}},
    )
    assert diagnostic is not None
    assert diagnostic.model_dump(mode="json") == {
        "error_code": "ANALYST_METRIC_MISMATCH",
        "field": "layout_score",
        "tool_value": 0.2081667857699924,
        "model_value": 0.0,
        "tool_source": "evaluate_tree_layout:objective.total_score",
        "workflow_phase": "analysis",
        "role": "climate_analyst",
        "raw_response_stored": False,
    }
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = AnalystMetricMismatchError(diagnostic)
    assert find_analyst_metric_mismatch(wrapped) == diagnostic
    assert "prompt" not in json.dumps(diagnostic.model_dump(mode="json")).casefold()
