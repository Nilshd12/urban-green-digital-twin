"""Baseline/layout comparison semantics and difference maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from urban_green_digital_twin.domain.models import (
    SimulationMetrics,
    SimulationResult,
    UrbanScenario,
)
from urban_green_digital_twin.visualization.colors import DIFFERENCE_SCALE
from urban_green_digital_twin.visualization.map_layers import axis_centers
from urban_green_digital_twin.visualization.temperature import animation_controls


@dataclass(frozen=True)
class MetricDeltas:
    """Layout minus baseline; negative temperature and area values are improvements."""

    mean_c: float
    maximum_c: float
    p95_c: float
    p99_c: float
    hot_area_m2: float
    path_temperature_c: float
    path_shade_fraction: float


def calculate_metric_deltas(baseline: SimulationMetrics, layout: SimulationMetrics) -> MetricDeltas:
    """Calculate visible deltas without hiding an unchanged maximum."""
    return MetricDeltas(
        mean_c=layout.daily_mean_temperature_c - baseline.daily_mean_temperature_c,
        maximum_c=layout.daily_max_temperature_c - baseline.daily_max_temperature_c,
        p95_c=layout.surface_temperature_p95_c - baseline.surface_temperature_p95_c,
        p99_c=layout.surface_temperature_p99_c - baseline.surface_temperature_p99_c,
        hot_area_m2=layout.maximum_hot_area_m2 - baseline.maximum_hot_area_m2,
        path_temperature_c=(
            layout.important_path_mean_surface_temperature_12_18_c
            - baseline.important_path_mean_surface_temperature_12_18_c
        ),
        path_shade_fraction=(
            layout.important_path_shade_fraction_12_18
            - baseline.important_path_shade_fraction_12_18
        ),
    )


def difference_array(baseline: SimulationResult, layout: SimulationResult) -> np.ndarray:
    """Return layout minus baseline, so negative values always mean cooling."""
    if baseline.temperatures_c.shape != layout.temperatures_c.shape:
        raise ValueError("comparison results must have identical shapes")
    return layout.temperatures_c - baseline.temperatures_c


def build_difference_figure(
    scenario: UrbanScenario,
    baseline: SimulationResult,
    layout: SimulationResult,
    *,
    time_index: int = 0,
    animate: bool = True,
) -> go.Figure:
    """Build a symmetric animated `layout - baseline` temperature-difference map."""
    differences = difference_array(baseline, layout)
    if not 0 <= time_index < differences.shape[0]:
        raise ValueError("time_index is outside the result time axis")
    limit = max(float(np.percentile(np.abs(differences), 99)), 0.1)
    x_m, y_m = axis_centers(scenario)

    def trace(index: int) -> go.Heatmap:
        return go.Heatmap(
            z=differences[index],
            x=x_m,
            y=y_m,
            zmin=-limit,
            zmax=limit,
            zmid=0,
            colorscale=DIFFERENCE_SCALE,
            colorbar={"title": "Layout - Baseline (K)"},
            hovertemplate="Differenz: %{z:.2f} K<br>Negativ = Kühlung<extra></extra>",
            name="Temperaturdifferenz",
        )

    figure = go.Figure(data=[trace(time_index)])
    if animate:
        figure.frames = tuple(
            go.Frame(name=f"time-{index}", data=[trace(index)], traces=[0])
            for index in range(differences.shape[0])
        )
        steps, menu = animation_controls(layout.hours)
        figure.update_layout(
            sliders=[
                {"active": time_index, "currentvalue": {"prefix": "Uhrzeit: "}, "steps": steps}
            ],
            updatemenus=[menu],
        )
    figure.update_layout(
        title="Differenzkarte: Layout minus Baseline · negativ bedeutet Kühlung",
        height=700,
        margin={"l": 50, "r": 40, "t": 65, "b": 90 if animate else 50},
    )
    figure.update_xaxes(title="x / Ost-West (m; Spalten)")
    figure.update_yaxes(title="y / Süd-Nord (m; row 0 unten)", scaleanchor="x", scaleratio=1)
    return figure
