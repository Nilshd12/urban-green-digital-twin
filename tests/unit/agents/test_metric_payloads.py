"""AGT-029 strict simulation-metric payload separation and diagnostics."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from urban_green_digital_twin.agents.metric_payloads import (
    SIMULATION_NUMERIC_METRIC_FIELDS,
    ToolResultSchemaError,
    find_tool_result_schema_error,
    simulation_metric_bundle,
)
from urban_green_digital_twin.agents.models import (
    NormalizedPlanningRequest,
    ToolResultSchemaDiagnostic,
)
from urban_green_digital_twin.agents.session import run_agent_workflow
from urban_green_digital_twin.agents.workflow import AgentWorkflowService
from urban_green_digital_twin.config import Settings


def _payload() -> dict[str, object]:
    return {
        "modeled_quantity": "modeled_urban_surface_temperature",
        "time_series": [
            {
                "hour": 12.0,
                "mean_temperature_c": 34.25,
                "max_temperature_c": 40.75,
                "min_temperature_c": 24.95,
                "hot_area_fraction": 0.125,
                "hot_area_m2": 96.0,
                "important_path_mean_temperature_c": 38.8,
                "important_path_max_temperature_c": 39.1,
                "important_path_shade_fraction": 0.03125,
            }
        ],
        "peak_mean_hour": 17.5,
        "peak_mean_temperature_c": 44.36803436279297,
        "peak_local_hour": 18.0,
        "peak_local_temperature_c": 56.493995666503906,
        "daily_mean_temperature_c": 37.43230438232422,
        "daily_max_temperature_c": 56.493995666503906,
        "daily_min_temperature_c": 24.601770401000977,
        "surface_temperature_p95_c": 52.22453308105469,
        "surface_temperature_p99_c": 53.082275390625,
        "mean_surface_temperature_12_18_c": 40.766483306884766,
        "maximum_hot_area_m2": 2724.0,
        "maximum_hot_area_fraction": 0.3554279749478079,
        "hot_area_change_vs_baseline_m2": -164.0,
        "cooling_effect_p95_c": 2.208308696746826,
        "mean_cooling_in_influenced_cells_c": 1.5543386936187744,
        "important_path_mean_surface_temperature_12_18_c": 47.47013854980469,
        "important_path_shade_fraction_12_18": 0.0,
        "final_mean_temperature_c": 42.6275520324707,
        "final_max_temperature_c": 52.58884811401367,
        "final_min_temperature_c": 30.38222312927246,
        "maximum_cooling_effect_c": 9.648391723632812,
        "average_cooling_effect_c": 0.2912549078464508,
        "existing_tree_count": 4,
        "added_tree_count": 6,
    }


def _bundle(payload: object):
    return simulation_metric_bundle(
        payload,
        tool_name="simulate_temperature",
        field_path="$.metrics",
        workflow_phase="analysis",
    )


@pytest.mark.unit
def test_agt_029_numeric_metrics_are_copied_as_exact_float_values() -> None:
    payload = _payload()

    bundle = _bundle(payload)

    assert set(bundle.numeric_metrics) == set(SIMULATION_NUMERIC_METRIC_FIELDS)
    assert (
        bundle.numeric_metrics["mean_surface_temperature_12_18_c"]
        == (payload["mean_surface_temperature_12_18_c"])
    )
    assert (
        bundle.numeric_metrics["surface_temperature_p95_c"]
        == (payload["surface_temperature_p95_c"])
    )
    assert bundle.numeric_metrics["maximum_hot_area_m2"] == payload["maximum_hot_area_m2"]
    assert (
        bundle.numeric_metrics["important_path_mean_surface_temperature_12_18_c"]
        == (payload["important_path_mean_surface_temperature_12_18_c"])
    )
    assert (
        bundle.numeric_metrics["important_path_shade_fraction_12_18"]
        == (payload["important_path_shade_fraction_12_18"])
    )
    assert bundle.numeric_metrics["existing_tree_count"] == 4.0
    assert all(isinstance(value, float) for value in bundle.numeric_metrics.values())


@pytest.mark.unit
def test_agt_029_modeled_quantity_and_time_series_remain_typed_metadata() -> None:
    payload = _payload()

    bundle = _bundle(payload)

    assert "modeled_quantity" not in bundle.numeric_metrics
    assert "time_series" not in bundle.numeric_metrics
    assert bundle.metadata.modeled_quantity == "modeled_urban_surface_temperature"
    assert bundle.metadata.time_series[0].mean_temperature_c == 34.25
    assert bundle.metadata.model_dump(mode="json") == {
        "modeled_quantity": payload["modeled_quantity"],
        "time_series": payload["time_series"],
    }


@pytest.mark.unit
def test_agt_029_text_in_required_numeric_field_is_controlled_schema_error() -> None:
    payload = _payload()
    payload["mean_surface_temperature_12_18_c"] = "forty"

    with pytest.raises(ToolResultSchemaError) as captured:
        _bundle(payload)

    diagnostic = find_tool_result_schema_error(captured.value)
    assert diagnostic is not None
    assert diagnostic.error_code == "TOOL_RESULT_SCHEMA_ERROR"
    assert diagnostic.tool_name == "simulate_temperature"
    assert diagnostic.field_path == "$.metrics.mean_surface_temperature_12_18_c"
    assert diagnostic.expected_type == "finite JSON number"
    assert diagnostic.actual_type == "string"
    assert diagnostic.value_preview == "<redacted string length=5>"
    assert diagnostic.workflow_phase == "analysis"
    assert not diagnostic.raw_response_stored


@pytest.mark.unit
def test_agt_029_boolean_is_not_coerced_to_numeric_metric() -> None:
    payload = _payload()
    payload["maximum_hot_area_m2"] = True

    with pytest.raises(ToolResultSchemaError) as captured:
        _bundle(payload)

    assert captured.value.diagnostic.actual_type == "boolean"
    assert captured.value.diagnostic.value_preview == "true"


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_agt_029_non_finite_numeric_metrics_are_rejected(invalid: float) -> None:
    payload = _payload()
    payload["surface_temperature_p95_c"] = invalid

    with pytest.raises(ToolResultSchemaError) as captured:
        _bundle(payload)

    assert captured.value.diagnostic.field_path == "$.metrics.surface_temperature_p95_c"
    assert captured.value.diagnostic.expected_type == "finite JSON number"


@pytest.mark.unit
def test_agt_029_unknown_metric_field_is_rejected_by_existing_strict_contract() -> None:
    payload = _payload()
    payload["unexpected_metadata"] = {"source": "unknown"}

    with pytest.raises(ToolResultSchemaError) as captured:
        _bundle(payload)

    diagnostic = captured.value.diagnostic
    assert diagnostic.field_path == "$.metrics.unexpected_metadata"
    assert diagnostic.expected_type == "known SimulationMetrics field"
    assert diagnostic.value_preview == "<object keys=1>"


@pytest.mark.unit
def test_agt_029_nested_time_series_values_are_also_strict_and_finite() -> None:
    payload = deepcopy(_payload())
    time_series = payload["time_series"]
    assert isinstance(time_series, list)
    first = time_series[0]
    assert isinstance(first, dict)
    first["hot_area_fraction"] = False

    with pytest.raises(ToolResultSchemaError) as captured:
        _bundle(payload)

    assert captured.value.diagnostic.field_path == "$.metrics.time_series[0].hot_area_fraction"
    assert captured.value.diagnostic.actual_type == "boolean"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agt_029_cli_persists_safe_schema_artifact_and_demo_uses_no_llm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    diagnostic = ToolResultSchemaDiagnostic(
        tool_name="simulate_temperature",
        field_path="$.metrics.mean_surface_temperature_12_18_c",
        expected_type="finite JSON number",
        actual_type="string",
        value_preview="<redacted string length=40>",
        workflow_phase="analysis",
    )

    async def fail_with_schema_error(self: AgentWorkflowService) -> object:
        del self
        raise ToolResultSchemaError(diagnostic)

    monkeypatch.setattr(AgentWorkflowService, "execute", fail_with_schema_error)
    request = NormalizedPlanningRequest(
        scenario_id="demo-city-square",
        user_request="Offline metric schema artifact.",
        tree_count=6,
        budget_units=30_000,
    )

    with pytest.raises(RuntimeError, match="TOOL_RESULT_SCHEMA_ERROR"):
        await run_agent_workflow(
            request,
            settings=Settings(_env_file=None),
            output=tmp_path,
            terminal_events=False,
        )

    artifact = json.loads((tmp_path / "tool_result_schema_error.json").read_text(encoding="utf-8"))
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert artifact == diagnostic.model_dump(mode="json")
    assert status["error_code"] == "TOOL_RESULT_SCHEMA_ERROR"
    assert status["workflow_phase"] == "analysis"
    assert status["llm_call_count"] == 0
