"""Deterministic synthetic daytime forcing without external data."""

from __future__ import annotations

import math

import numpy as np

from urban_green_digital_twin.domain.models import SimulationConfig, WeatherProfile


def generate_weather(config: SimulationConfig) -> WeatherProfile:
    """Generate ambient temperature, solar intensity and synthetic sun geometry."""
    hours = np.linspace(
        config.start_hour,
        config.end_hour,
        config.step_count,
        dtype=np.float64,
    )
    ambient = 35.0 - 0.14 * np.square(hours - 16.0)
    solar = np.sin(np.pi * np.clip((hours - 7.0) / 13.0, 0.0, 1.0))
    solar = np.clip(solar, 0.0, 1.0)
    direction = 105.0 + (hours - config.start_hour) / (config.end_hour - config.start_hour) * 150.0
    altitude = 5.0 + 62.0 * np.power(solar, 0.8)
    return WeatherProfile(
        hours=tuple(float(value) for value in hours),
        ambient_temperature_c=tuple(float(value) for value in ambient),
        solar_intensity=tuple(float(value) for value in solar),
        sun_direction_deg=tuple(float(value) for value in direction),
        sun_altitude_deg=tuple(float(value) for value in altitude),
    )


def shadow_direction(direction_deg: float) -> tuple[float, float]:
    """Map synthetic sun direction to the opposite row/column shadow vector."""
    radians = math.radians(direction_deg)
    return math.cos(radians), -math.sin(radians)
