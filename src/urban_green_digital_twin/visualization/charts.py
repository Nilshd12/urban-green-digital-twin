"""Time-series charts derived from immutable result arrays and metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from urban_green_digital_twin.domain.models import SimulationResult, UrbanScenario


def _series(result: SimulationResult, scenario: UrbanScenario) -> dict[str, np.ndarray]:
    relevant = np.asarray(scenario.relevant_outdoor_mask, dtype=bool)
    return {
        "mean": np.asarray([item.mean_temperature_c for item in result.metrics.time_series]),
        "p95": np.percentile(result.temperatures_c[:, relevant], 95, axis=1),
        "path": np.asarray(
            [item.important_path_mean_temperature_c for item in result.metrics.time_series]
        ),
        "shade": np.asarray(
            [item.important_path_shade_fraction for item in result.metrics.time_series]
        ),
    }


def build_day_chart(
    scenario: UrbanScenario,
    results: Sequence[tuple[str, SimulationResult]],
    *,
    selected_hour: float | None = None,
) -> go.Figure:
    """Build synchronized mean, P95, path-temperature and path-shadow curves."""
    if not results:
        raise ValueError("at least one result is required")
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    palette = ["#1d4ed8", "#15803d"]
    for result_index, (label, result) in enumerate(results):
        values = _series(result, scenario)
        color = palette[result_index % len(palette)]
        for name, title, dash in (
            ("mean", "Räumliches Mittel", "solid"),
            ("p95", "P95", "dash"),
            ("path", "Wichtige Fußwege", "dot"),
        ):
            figure.add_trace(
                go.Scatter(
                    x=result.hours,
                    y=values[name],
                    mode="lines+markers",
                    name=f"{label}: {title}",
                    line={"color": color, "dash": dash},
                    hovertemplate="%{x:.1f} Uhr · %{y:.1f} °C<extra></extra>",
                ),
                secondary_y=False,
            )
        figure.add_trace(
            go.Scatter(
                x=result.hours,
                y=values["shade"] * 100,
                mode="lines",
                name=f"{label}: Wegschatten",
                line={"color": color, "dash": "longdash"},
                hovertemplate="%{x:.1f} Uhr · %{y:.1f} %<extra></extra>",
            ),
            secondary_y=True,
        )
    if selected_hour is not None:
        figure.add_vline(x=selected_hour, line_dash="dash", line_color="#6b7280")
    figure.update_layout(
        title="Tagesverlauf der modellierten urbanen Oberflächentemperatur",
        height=500,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.2},
    )
    figure.update_xaxes(title="Synthetische Uhrzeit")
    figure.update_yaxes(title="Modellierte Oberflächentemperatur (°C)", secondary_y=False)
    figure.update_yaxes(title="Wegschatten (%)", range=[0, 100], secondary_y=True)
    return figure
