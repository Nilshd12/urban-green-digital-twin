"""Consistent German presentation formatting with honest precision."""

from __future__ import annotations

import math


def format_temperature(value: float | None, *, difference: bool = False) -> str:
    """Format an absolute surface temperature or a temperature difference."""
    if value is None or not math.isfinite(value):
        return "-"
    unit = "K" if difference else "°C"
    prefix = "+" if difference and value > 0 else ""
    return f"{prefix}{value:.1f} {unit}".replace(".", ",")


def format_area(value: float | None, *, difference: bool = False) -> str:
    """Format square metres without implying sub-cell precision."""
    if value is None or not math.isfinite(value):
        return "-"
    prefix = "+" if difference and value > 0 else ""
    return f"{prefix}{value:.0f} m²".replace(".", ",")


def format_percent(value: float | None, *, difference: bool = False) -> str:
    """Format a fraction as percentage or percentage-point difference."""
    if value is None or not math.isfinite(value):
        return "-"
    scaled = value * 100
    prefix = "+" if difference and scaled > 0 else ""
    unit = "Prozentpunkte" if difference else "%"
    return f"{prefix}{scaled:.1f} {unit}".replace(".", ",")


def format_hour(value: float | None) -> str:
    """Format decimal hours at minute precision."""
    if value is None or not math.isfinite(value):
        return "-"
    hour = int(value)
    minute = round((value - hour) * 60)
    return f"{hour:02d}:{minute:02d} Uhr"


def format_duration_ms(value: float | int | None) -> str:
    """Format runtimes compactly in milliseconds or seconds."""
    if value is None or not math.isfinite(float(value)):
        return "-"
    if value < 1000:
        return f"{value:.0f} ms"
    return f"{value / 1000:.2f} s".replace(".", ",")
