"""Temperature scale and animation helpers independent of Streamlit."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from urban_green_digital_twin.visualization.colors import TEMPERATURE_SCALE


def shared_temperature_range(*arrays: np.ndarray) -> tuple[float, float]:
    """Return one robust shared color range while preserving raw hover values."""
    if not arrays:
        raise ValueError("at least one temperature array is required")
    flattened = np.concatenate([np.asarray(item, dtype=float).ravel() for item in arrays])
    finite = flattened[np.isfinite(flattened)]
    if not finite.size:
        raise ValueError("temperature arrays contain no finite values")
    lower, upper = np.percentile(finite, [2, 98])
    if upper <= lower:
        lower, upper = float(np.min(finite)), float(np.max(finite))
    if upper <= lower:
        upper = lower + 1.0
    return float(lower), float(upper)


def temperature_heatmap(
    values: np.ndarray,
    x_m: Sequence[float],
    y_m: Sequence[float],
    customdata: np.ndarray,
    color_range: tuple[float, float],
    *,
    showscale: bool = True,
) -> go.Heatmap:
    """Build one heatmap; row 0 maps to the lowest y coordinate."""
    return go.Heatmap(
        z=np.asarray(values),
        x=tuple(x_m),
        y=tuple(y_m),
        customdata=customdata,
        colorscale=TEMPERATURE_SCALE,
        zmin=color_range[0],
        zmax=color_range[1],
        colorbar={"title": "Modellierte<br>Oberfläche (°C)"},
        showscale=showscale,
        name="Modellierte Oberflächentemperatur",
        hovertemplate=(
            "Raster (%{customdata[0]}, %{customdata[1]})<br>"
            "Position %{customdata[2]:.1f} m / %{customdata[3]:.1f} m<br>"
            "Material: %{customdata[4]}<br>"
            "Modellierte Oberfläche: %{z:.1f} °C<br>"
            "Schatten: %{customdata[5]:.2f}<br>"
            "%{customdata[6]}<extra></extra>"
        ),
    )


def animation_controls(hours: Sequence[float]) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Return Plotly slider steps and Play/Pause controls for calculated timestamps."""
    steps = [
        {
            "args": [[f"time-{index}"], {"frame": {"duration": 300, "redraw": True}}],
            "label": f"{hour:04.1f}".replace(".0", ":00").replace(".5", ":30"),
            "method": "animate",
        }
        for index, hour in enumerate(hours)
    ]
    menu = {
        "type": "buttons",
        "direction": "left",
        "buttons": [
            {
                "label": "▶ Abspielen",
                "method": "animate",
                "args": [None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True}],
            },
            {
                "label": "⏸ Pause",
                "method": "animate",
                "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}],
            },
        ],
        "x": 0.0,
        "y": -0.08,
    }
    return steps, menu
