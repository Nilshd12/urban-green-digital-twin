"""Streamlit controls around pure Plotly map builders."""

from __future__ import annotations

from typing import cast

import streamlit as st

from urban_green_digital_twin.ui.view_models import SimulationView
from urban_green_digital_twin.visualization.map_layers import MapMode, build_map_figure

_MODE_LABELS: dict[str, str] = {
    "temperature": "Modellierte Oberflächentemperatur",
    "materials": "Materialtypen",
    "building_shadow": "Gebäudeschatten",
    "tree_shadow": "Baumschatten",
    "combined_shadow": "Gesamtschatten",
}

_OVERLAY_LABELS: dict[str, str] = {
    "important_paths": "Wichtige Fußwege",
    "normal_paths": "Weitere Wege",
    "plantable": "Pflanzflächen",
    "utilities": "Leitungsschutzzonen",
    "restricted": "Sperrflächen",
    "buildings": "Gebäude",
    "trees": "Baumpositionen",
}


def render_map(
    view: SimulationView,
    *,
    color_range: tuple[float, float],
    key_prefix: str,
) -> tuple[object, int]:
    """Render layer selection, explicit timestamp and a self-contained Plotly animation."""
    controls = st.columns([1, 2, 2])
    with controls[0]:
        mode = st.selectbox(
            "Hauptansicht",
            list(_MODE_LABELS),
            format_func=_MODE_LABELS.get,
            key=f"{key_prefix}-map-mode",
        )
    with controls[1]:
        overlays = st.multiselect(
            "Kartenebenen",
            list(_OVERLAY_LABELS),
            default=["important_paths", "buildings", "trees"],
            format_func=_OVERLAY_LABELS.get,
            key=f"{key_prefix}-overlays",
        )
    with controls[2]:
        index = st.slider(
            "Startzeit der Kartenansicht",
            min_value=0,
            max_value=len(view.result.hours) - 1,
            value=18,
            format="Zeitschritt %d",
            key=f"{key_prefix}-time-index",
            help="Die Plotly-Leiste unter der Karte navigiert anschließend ohne Neuberechnung.",
        )
        st.caption(f"Gewählt: {view.result.hours[index]:04.1f} Uhr")
    figure = build_map_figure(
        view.scenario,
        view.result,
        view.additional_trees,
        mode=cast(MapMode, mode),
        time_index=index,
        overlays=overlays,
        color_range=color_range,
        animate=True,
    )
    st.plotly_chart(figure, use_container_width=True, key=f"{key_prefix}-map")
    st.caption(
        "Rasterorientierung: Spalten verlaufen auf der x-Achse, Zeilen auf der y-Achse; "
        "row 0 liegt unten. Rohwerte bleiben im Hover sichtbar, auch wenn die Farbskala robust ist."
    )
    return figure, index
