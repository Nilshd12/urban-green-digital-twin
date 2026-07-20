"""Streamlit adapter for time-series figures."""

from collections.abc import Sequence

import streamlit as st

from urban_green_digital_twin.domain.models import SimulationResult, UrbanScenario
from urban_green_digital_twin.visualization.charts import build_day_chart


def render_charts(
    scenario: UrbanScenario,
    results: Sequence[tuple[str, SimulationResult]],
    selected_hour: float,
) -> None:
    """Render synchronized day curves from already calculated arrays."""
    st.subheader("Tagesverlauf")
    figure = build_day_chart(scenario, results, selected_hour=selected_hour)
    st.plotly_chart(figure, use_container_width=True)
