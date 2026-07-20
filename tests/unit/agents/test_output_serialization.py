"""AGT-015 JSON serialization contracts for every concrete LLM output schema."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from google.adk.events import Event as AdkEvent
from google.adk.flows.llm_flows._output_schema_processor import (
    get_structured_model_response,
)
from google.adk.tools.set_model_response_tool import SetModelResponseTool
from google.genai import types
from pydantic import BaseModel, ValidationError

from urban_green_digital_twin.agents.models import (
    AuditorAssessmentOutput,
    AuditorOutput,
    AuditReport,
    ClimateAssessmentOutput,
    CoordinatorFinalAssessmentOutput,
    CoordinatorPlanOutput,
    PlannerProposalOutput,
    PlannerRevisionOutput,
)


def _coordinator_payload() -> dict[str, object]:
    return {
        "request_id": "request-json-native",
        "workflow_steps": ["scenario_and_baseline", "planner", "auditor"],
        "decision_summary": "Feste Schritte bestätigt.",
        "next_requested_action": "load_baseline_and_plan",
    }


def _planner_payload() -> dict[str, object]:
    tree = {
        "position": {"row": 2, "col": 3},
        "species": "SMALL",
        "evidence_summary": "Synthetische Kandidatenevidenz.",
    }
    return {
        "trees": [tree],
        "evidence_summary": "Synthetischer Offline-Vorschlag.",
        "assumptions": ["Keine reale Planung."],
    }


def _planner_revision_payload() -> dict[str, object]:
    return {
        "correction_request_id": "CR-001",
        "replacements": [
            {
                "rejected_tree_id": "planned-06",
                "position": {"row": 23, "col": 5},
                "species": "SMALL",
                "evidence_summary": "Freier synthetischer MCP-Kandidat.",
            }
        ],
        "evidence_summary": "Partielle Korrektur.",
        "assumptions": ["Keine reale Planung."],
    }


def _auditor_payload() -> dict[str, object]:
    return {
        "proposal_id": "proposal-json-native",
        "approved": True,
        "tool_result_reference": "tool-json-native",
        "violations": [],
        "accepted_positions": [{"row": 2, "col": 3}],
        "rejected_positions": [],
        "correction_request": None,
        "next_action": "climate_analysis",
    }


def _auditor_assessment_payload() -> dict[str, object]:
    return {
        "assessment_summary": "Alle deterministisch geprüften Regeln sind erfüllt.",
        "evidence_summary": "Das Validierungswerkzeug meldet keine Verletzung.",
        "assumptions": ["Synthetische Demonstration."],
    }


def _metric_payload() -> dict[str, object]:
    return {
        "metric_name": "mean_temperature_12_18",
        "baseline_value": 41.0,
        "layout_value": 40.5,
        "difference": -0.5,
        "unit": "°C",
        "evidence_reference": "evaluation-json-native",
    }


def _climate_payload() -> dict[str, object]:
    return {
        "assessment_summary": "Das auditierte Layout zeigt eine thermische Wirkung.",
        "trade_offs": [
            {
                "topic": "Lokale Wirkung",
                "assessment": "Die räumliche Wirkung bleibt synthetisch begrenzt.",
            }
        ],
        "recommendation": "Als wissenschaftliche Demonstration verwenden.",
        "evidence_summary": "Die bereitgestellte Evidenz ist für den Vergleich vollständig.",
        "assumptions": ["Keine reale Planung."],
    }


def _final_decision_payload() -> dict[str, object]:
    return {
        "decision_summary": "Synthetisches Layout freigegeben.",
        "accepted_trade_offs": ["Begrenzte Übertragbarkeit."],
        "unresolved_limitations": ["Keine reale Planungsgrundlage."],
        "recommendation_summary": "Als Demonstration nachvollziehbar.",
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "payload"),
    [
        (CoordinatorPlanOutput, _coordinator_payload()),
        (PlannerProposalOutput, _planner_payload()),
        (PlannerRevisionOutput, _planner_revision_payload()),
        (AuditorAssessmentOutput, _auditor_assessment_payload()),
        (ClimateAssessmentOutput, _climate_payload()),
        (CoordinatorFinalAssessmentOutput, _final_decision_payload()),
    ],
    ids=[
        "coordinator-plan",
        "planner",
        "planner-revision",
        "auditor",
        "climate-analyst",
        "final-decision",
    ],
)
def test_every_llm_output_schema_has_json_native_python_dump(
    schema: type[BaseModel],
    payload: dict[str, object],
) -> None:
    validated = schema.model_validate(payload)
    dumped = validated.model_dump(exclude_none=True)
    encoded = json.dumps(dumped, ensure_ascii=False)
    assert json.loads(encoded)


@pytest.mark.unit
def test_auditor_output_excludes_application_timestamp() -> None:
    output = AuditorAssessmentOutput.model_validate(_auditor_assessment_payload())
    assert "validation_timestamp" not in AuditorAssessmentOutput.model_fields
    assert "validation_timestamp" not in output.model_dump(exclude_none=True)
    assert set(AuditorAssessmentOutput.model_fields) == {
        "assessment_summary",
        "evidence_summary",
        "assumptions",
    }


@pytest.mark.unit
def test_application_adds_timezone_aware_utc_audit_timestamp() -> None:
    output = AuditorAssessmentOutput.model_validate(_auditor_assessment_payload())
    supplied = datetime.fromisoformat("2026-07-17T15:30:00+02:00")
    report = AuditReport.from_output(
        output,
        authoritative_output=AuditorOutput.model_validate(_auditor_payload()),
        validation_timestamp=supplied,
    )

    assert report.validation_timestamp.tzinfo is not None
    assert report.validation_timestamp.utcoffset() == UTC.utcoffset(None)
    assert report.validation_timestamp.isoformat() == "2026-07-17T13:30:00+00:00"


@pytest.mark.unit
def test_audit_report_model_validate_accepts_aware_timestamp_and_rejects_naive() -> None:
    aware_payload = {
        **_auditor_payload(),
        **_auditor_assessment_payload(),
        "validation_timestamp": "2026-07-17T13:30:00Z",
    }
    report = AuditReport.model_validate(aware_payload)
    assert report.validation_timestamp.tzinfo is not None

    with pytest.raises(ValidationError, match="timezone-aware"):
        AuditReport.model_validate(
            {
                **_auditor_payload(),
                **_auditor_assessment_payload(),
                "validation_timestamp": "2026-07-17T13:30:00",
            }
        )


@pytest.mark.unit
def test_nested_domain_audit_timestamp_serializes_as_utc_iso_8601() -> None:
    class AuditEnvelope(BaseModel):
        audit: AuditReport

    report = AuditReport.from_output(
        AuditorAssessmentOutput.model_validate(_auditor_assessment_payload()),
        authoritative_output=AuditorOutput.model_validate(_auditor_payload()),
        validation_timestamp=datetime(2026, 7, 17, 13, 30, tzinfo=UTC),
    )
    dumped = AuditEnvelope(audit=report).model_dump(mode="json", exclude_none=True)
    encoded = json.dumps(dumped, ensure_ascii=False)

    assert json.loads(encoded)["audit"]["validation_timestamp"] == "2026-07-17T13:30:00Z"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_actual_adk_set_model_response_and_output_processor_are_json_safe() -> None:
    payload = _auditor_assessment_payload()
    tool = SetModelResponseTool(AuditorAssessmentOutput)
    tool_context = MagicMock()

    result = await tool.run_async(args=payload, tool_context=tool_context)
    assert json.loads(json.dumps(result, ensure_ascii=False))["assessment_summary"]

    event = AdkEvent(
        author="auditor",
        invocation_id="offline-invocation",
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="structured-auditor",
                        name="set_model_response",
                        response=result,
                    )
                )
            ],
        ),
    )
    serialized = get_structured_model_response(event)
    assert serialized is not None
    assert json.loads(serialized)["assessment_summary"] == payload["assessment_summary"]
