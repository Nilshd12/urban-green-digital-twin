"""UI formatting tests for German presentation precision."""

import math

import pytest

from urban_green_digital_twin.ui.formatting import (
    format_area,
    format_duration_ms,
    format_hour,
    format_percent,
    format_temperature,
)


@pytest.mark.unit
def test_ui_formatting_temperature_area_percentage_and_time() -> None:
    """UI-003: values use documented units and conservative precision."""
    assert format_temperature(37.724) == "37,7 °C"
    assert format_temperature(-0.289, difference=True) == "-0,3 K"
    assert format_area(112.4) == "112 m²"
    assert format_area(-112, difference=True) == "-112 m²"
    assert format_percent(0.028926) == "2,9 %"
    assert format_percent(0.01, difference=True) == "+1,0 Prozentpunkte"
    assert format_hour(17.5) == "17:30 Uhr"
    assert format_duration_ms(250) == "250 ms"
    assert format_duration_ms(1_250) == "1,25 s"


@pytest.mark.unit
def test_ui_formatting_missing_and_non_finite_values_are_visible() -> None:
    """UI-009: missing values never become misleading numeric text."""
    assert format_temperature(None) == "-"
    assert format_area(math.nan) == "-"
    assert format_percent(math.inf) == "-"
    assert format_hour(None) == "-"
