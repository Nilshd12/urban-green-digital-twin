"""Streamlit adapter for pure optimization-state map overlays."""

import streamlit as st

from urban_green_digital_twin.optimization.service import OptimizationRunData
from urban_green_digital_twin.visualization.candidates import candidate_traces
from urban_green_digital_twin.visualization.map_layers import build_map_figure
from urban_green_digital_twin.visualization.temperature import shared_temperature_range


def render_candidate_map(run: OptimizationRunData) -> None:
    """Render selectable preselected, rejected and final candidate states."""
    show = st.multiselect(
        "Optimierungszustände auf der Karte",
        ["candidates", "rejected", "final"],
        default=["candidates", "final"],
        format_func={
            "candidates": "Vorausgewählte Kandidaten",
            "rejected": "Abgelehnte Kandidaten",
            "final": "Finale Positionen",
        }.get,
    )
    color_range = shared_temperature_range(
        run.baseline_result.temperatures_c, run.optimized_result.temperatures_c
    )
    figure = build_map_figure(
        run.scenario,
        run.optimized_result,
        run.result.optimized_layout,
        time_index=18,
        overlays=("important_paths", "utilities", "restricted", "buildings"),
        color_range=color_range,
        animate=False,
    )
    traces = candidate_traces(
        run.result.candidates if "candidates" in show else (),
        run.result.rejected_candidates if "rejected" in show else (),
        run.result.optimized_layout if "final" in show else (),
        run.scenario.cell_size_m,
    )
    for trace in traces:
        figure.add_trace(trace)
    st.plotly_chart(figure, use_container_width=True)
