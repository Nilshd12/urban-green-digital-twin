"""Typed separation and diagnostics for deterministic simulation metric payloads."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import ValidationError

from urban_green_digital_twin.agents.models import (
    SimulationMetricBundle,
    SimulationMetricMetadata,
    ToolResultSchemaDiagnostic,
)
from urban_green_digital_twin.domain.models import SimulationMetrics

SIMULATION_METRIC_METADATA_FIELDS = ("modeled_quantity", "time_series")
SIMULATION_NUMERIC_METRIC_FIELDS = (
    "peak_mean_hour",
    "peak_mean_temperature_c",
    "peak_local_hour",
    "peak_local_temperature_c",
    "daily_mean_temperature_c",
    "daily_max_temperature_c",
    "daily_min_temperature_c",
    "surface_temperature_p95_c",
    "surface_temperature_p99_c",
    "mean_surface_temperature_12_18_c",
    "maximum_hot_area_m2",
    "maximum_hot_area_fraction",
    "hot_area_change_vs_baseline_m2",
    "cooling_effect_p95_c",
    "mean_cooling_in_influenced_cells_c",
    "important_path_mean_surface_temperature_12_18_c",
    "important_path_shade_fraction_12_18",
    "final_mean_temperature_c",
    "final_max_temperature_c",
    "final_min_temperature_c",
    "maximum_cooling_effect_c",
    "average_cooling_effect_c",
    "existing_tree_count",
    "added_tree_count",
)
_INTEGER_METRIC_FIELDS = ("existing_tree_count", "added_tree_count")
_TIME_STEP_FIELDS = (
    "hour",
    "mean_temperature_c",
    "max_temperature_c",
    "min_temperature_c",
    "hot_area_fraction",
    "hot_area_m2",
    "important_path_mean_temperature_c",
    "important_path_max_temperature_c",
    "important_path_shade_fraction",
)
_ALL_METRIC_FIELDS = frozenset(
    (*SIMULATION_METRIC_METADATA_FIELDS, *SIMULATION_NUMERIC_METRIC_FIELDS)
)
_ALL_TIME_STEP_FIELDS = frozenset(_TIME_STEP_FIELDS)


class ToolResultSchemaError(RuntimeError):
    """Controlled failure for one invalid deterministic tool-result field."""

    def __init__(self, diagnostic: ToolResultSchemaDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(
            "TOOL_RESULT_SCHEMA_ERROR: "
            f"tool={diagnostic.tool_name} field={diagnostic.field_path} "
            f"expected={diagnostic.expected_type} actual={diagnostic.actual_type} "
            f"phase={diagnostic.workflow_phase}"
        )


def simulation_metric_bundle(
    payload: object,
    *,
    tool_name: str,
    field_path: str,
    workflow_phase: str,
) -> SimulationMetricBundle:
    """Validate one complete SimulationMetrics payload without lossy coercion."""
    if not isinstance(payload, Mapping):
        _raise_schema_error(
            tool_name=tool_name,
            field_path=field_path,
            expected_type="SimulationMetrics object",
            value=payload,
            workflow_phase=workflow_phase,
        )
    metric_payload = dict(payload)
    actual_fields = set(metric_payload)
    missing_fields = sorted(_ALL_METRIC_FIELDS - actual_fields)
    if missing_fields:
        _raise_schema_error(
            tool_name=tool_name,
            field_path=_child_path(field_path, missing_fields[0]),
            expected_type="required SimulationMetrics field",
            value=_Missing,
            workflow_phase=workflow_phase,
        )
    unknown_fields = sorted(actual_fields - _ALL_METRIC_FIELDS)
    if unknown_fields:
        unknown = unknown_fields[0]
        _raise_schema_error(
            tool_name=tool_name,
            field_path=_child_path(field_path, unknown),
            expected_type="known SimulationMetrics field",
            value=metric_payload[unknown],
            workflow_phase=workflow_phase,
        )

    modeled_quantity = metric_payload["modeled_quantity"]
    if not isinstance(modeled_quantity, str):
        _raise_schema_error(
            tool_name=tool_name,
            field_path=_child_path(field_path, "modeled_quantity"),
            expected_type="string literal 'modeled_urban_surface_temperature'",
            value=modeled_quantity,
            workflow_phase=workflow_phase,
        )

    time_series = metric_payload["time_series"]
    if not isinstance(time_series, (list, tuple)):
        _raise_schema_error(
            tool_name=tool_name,
            field_path=_child_path(field_path, "time_series"),
            expected_type="array of TimeStepMetrics objects",
            value=time_series,
            workflow_phase=workflow_phase,
        )
    _validate_time_series(
        time_series,
        tool_name=tool_name,
        field_path=_child_path(field_path, "time_series"),
        workflow_phase=workflow_phase,
    )

    for metric_name in SIMULATION_NUMERIC_METRIC_FIELDS:
        value = metric_payload[metric_name]
        expected_type = (
            "non-negative JSON integer"
            if metric_name in _INTEGER_METRIC_FIELDS
            else "finite JSON number"
        )
        if metric_name in _INTEGER_METRIC_FIELDS:
            valid = isinstance(value, int) and not isinstance(value, bool)
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not valid or not math.isfinite(float(value)):
            _raise_schema_error(
                tool_name=tool_name,
                field_path=_child_path(field_path, metric_name),
                expected_type=expected_type,
                value=value,
                workflow_phase=workflow_phase,
            )

    try:
        validated = SimulationMetrics.model_validate(metric_payload)
    except ValidationError as error:
        detail = error.errors(include_url=False, include_context=False, include_input=True)[0]
        location = tuple(detail.get("loc", ()))
        invalid_value = detail.get("input", _Missing)
        _raise_schema_error(
            tool_name=tool_name,
            field_path=_location_path(field_path, location),
            expected_type="value permitted by SimulationMetrics",
            value=invalid_value,
            workflow_phase=workflow_phase,
        )

    return SimulationMetricBundle(
        numeric_metrics={
            metric_name: float(getattr(validated, metric_name))
            for metric_name in SIMULATION_NUMERIC_METRIC_FIELDS
        },
        metadata=SimulationMetricMetadata(
            modeled_quantity=validated.modeled_quantity,
            time_series=validated.time_series,
        ),
    )


def find_tool_result_schema_error(
    error: BaseException,
) -> ToolResultSchemaDiagnostic | None:
    """Find a safe tool-result diagnostic through chained or grouped exceptions."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ToolResultSchemaError):
            return current.diagnostic
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


def _validate_time_series(
    time_series: Sequence[object],
    *,
    tool_name: str,
    field_path: str,
    workflow_phase: str,
) -> None:
    for index, item in enumerate(time_series):
        item_path = f"{field_path}[{index}]"
        if not isinstance(item, Mapping):
            _raise_schema_error(
                tool_name=tool_name,
                field_path=item_path,
                expected_type="TimeStepMetrics object",
                value=item,
                workflow_phase=workflow_phase,
            )
        item_payload = dict(item)
        actual_fields = set(item_payload)
        missing_fields = sorted(_ALL_TIME_STEP_FIELDS - actual_fields)
        if missing_fields:
            _raise_schema_error(
                tool_name=tool_name,
                field_path=_child_path(item_path, missing_fields[0]),
                expected_type="required TimeStepMetrics field",
                value=_Missing,
                workflow_phase=workflow_phase,
            )
        unknown_fields = sorted(actual_fields - _ALL_TIME_STEP_FIELDS)
        if unknown_fields:
            unknown = unknown_fields[0]
            _raise_schema_error(
                tool_name=tool_name,
                field_path=_child_path(item_path, unknown),
                expected_type="known TimeStepMetrics field",
                value=item_payload[unknown],
                workflow_phase=workflow_phase,
            )
        for metric_name in _TIME_STEP_FIELDS:
            value = item_payload[metric_name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                _raise_schema_error(
                    tool_name=tool_name,
                    field_path=_child_path(item_path, metric_name),
                    expected_type="finite JSON number",
                    value=value,
                    workflow_phase=workflow_phase,
                )


def _raise_schema_error(
    *,
    tool_name: str,
    field_path: str,
    expected_type: str,
    value: object,
    workflow_phase: str,
) -> None:
    raise ToolResultSchemaError(
        ToolResultSchemaDiagnostic(
            tool_name=tool_name,
            field_path=field_path,
            expected_type=expected_type,
            actual_type=_json_type_name(value),
            value_preview=_redacted_preview(value),
            workflow_phase=workflow_phase,
        )
    )


def _json_type_name(value: object) -> str:
    if value is _Missing:
        return "missing"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "array"
    return type(value).__name__


def _redacted_preview(value: object) -> str:
    if value is _Missing:
        return "<missing>"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f"<redacted string length={len(value)}>"
    if isinstance(value, Mapping):
        return f"<object keys={len(value)}>"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return f"<array items={len(value)}>"
    return f"<{type(value).__name__}>"


def _child_path(parent: str, field: str) -> str:
    return f"{parent}.{field}"


def _location_path(parent: str, location: tuple[object, ...]) -> str:
    result = parent
    for part in location:
        result += f"[{part}]" if isinstance(part, int) else f".{part}"
    return result


class _MissingType:
    pass


_Missing = _MissingType()
