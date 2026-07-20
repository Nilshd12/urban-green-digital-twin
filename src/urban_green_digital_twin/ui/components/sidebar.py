"""Safe controls with no unrestricted scientific parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import streamlit as st

from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import UrbanScenario
from urban_green_digital_twin.ui.view_models import RunSelection


@dataclass(frozen=True)
class SidebarValues:
    """Validated values returned by the sidebar controls."""

    backend: SimulationBackend
    selection: RunSelection
    hot_threshold_c: float
    start_clicked: bool
    reset_clicked: bool


def render_sidebar(scenario: UrbanScenario) -> SidebarValues:
    """Render explicit controls; JAX remains the default and no fallback exists."""
    with st.sidebar:
        st.header("Simulation")
        st.selectbox("Synthetisches Szenario", [scenario.name], disabled=True)
        backend_value = st.selectbox(
            "Numerisches Backend",
            [SimulationBackend.JAX.value, SimulationBackend.NUMPY.value],
            index=0,
            help="NumPy ist ein bewusst gewähltes Referenzbackend; es gibt keinen Fallback.",
        )
        selection_value = st.radio(
            "Ansicht berechnen",
            [RunSelection.BASELINE.value, RunSelection.LAYOUT.value, RunSelection.COMPARISON.value],
            format_func={
                RunSelection.BASELINE.value: "Baseline",
                RunSelection.LAYOUT.value: "Beispiel-Baumlayout",
                RunSelection.COMPARISON.value: "Baseline/Layout-Vergleich",
            }.get,
        )
        threshold = st.slider(
            "Hitzeschwelle (°C)",
            min_value=40.0,
            max_value=65.0,
            value=float(scenario.default_config.hot_threshold_c),
            step=1.0,
            help="Schwelle für stark hitzebelastete relevante Außenflächen.",
        )
        with st.expander("Modellrahmen"):
            st.write(
                f"{scenario.height} x {scenario.width} Zellen · "
                f"{scenario.cell_size_m:.0f} m Zellkante · 08:00-20:00 Uhr · "
                "30-Minuten-Schritte"
            )
            st.caption("Weitere fachliche Parameter sind bewusst nicht frei editierbar.")
        start = st.button("Simulation starten", type="primary", use_container_width=True)
        reset = st.button("Ergebnisse zurücksetzen", use_container_width=True)
    return SidebarValues(
        backend=SimulationBackend(cast(str, backend_value)),
        selection=RunSelection(cast(str, selection_value)),
        hot_threshold_c=float(threshold),
        start_clicked=start,
        reset_clicked=reset,
    )
