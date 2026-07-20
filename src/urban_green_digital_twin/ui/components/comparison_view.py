"""Visible comparison metrics and robust-evaluation explanation."""

import streamlit as st

from urban_green_digital_twin.domain.models import SimulationMetrics
from urban_green_digital_twin.ui.formatting import format_area, format_percent, format_temperature
from urban_green_digital_twin.visualization.comparison import calculate_metric_deltas


def render_comparison(baseline: SimulationMetrics, layout: SimulationMetrics) -> None:
    """Render layout-minus-baseline deltas including the unchanged maximum."""
    delta = calculate_metric_deltas(baseline, layout)
    st.subheader("Vergleich · Layout minus Baseline")
    st.caption("Negative Temperatur- und Flächendifferenzen bedeuten eine Verbesserung.")
    first = st.columns(5)
    first[0].metric(
        "Mittelwert",
        format_temperature(layout.daily_mean_temperature_c),
        format_temperature(delta.mean_c, difference=True),
    )
    first[1].metric(
        "Maximum",
        format_temperature(layout.daily_max_temperature_c),
        format_temperature(delta.maximum_c, difference=True),
    )
    first[2].metric(
        "P95",
        format_temperature(layout.surface_temperature_p95_c),
        format_temperature(delta.p95_c, difference=True),
    )
    first[3].metric(
        "P99",
        format_temperature(layout.surface_temperature_p99_c),
        format_temperature(delta.p99_c, difference=True),
    )
    first[4].metric(
        "Heiße Fläche",
        format_area(layout.maximum_hot_area_m2),
        format_area(delta.hot_area_m2, difference=True),
    )
    second = st.columns(5)
    second[0].metric(
        "Fußwegtemperatur",
        format_temperature(layout.important_path_mean_surface_temperature_12_18_c),
        format_temperature(delta.path_temperature_c, difference=True),
    )
    second[1].metric(
        "Fußwegschatten",
        format_percent(layout.important_path_shade_fraction_12_18),
        format_percent(delta.path_shade_fraction, difference=True),
    )
    second[2].metric(
        "Mittlere Kühlwirkung", format_temperature(layout.average_cooling_effect_c, difference=True)
    )
    second[3].metric(
        "P95-Kühlwirkung", format_temperature(layout.cooling_effect_p95_c, difference=True)
    )
    second[4].metric(
        "Maximale lokale Kühlung",
        format_temperature(layout.maximum_cooling_effect_c, difference=True),
    )
    hot_percent = (
        100 * delta.hot_area_m2 / baseline.maximum_hot_area_m2
        if baseline.maximum_hot_area_m2
        else None
    )
    if hot_percent is not None:
        st.caption(
            f"Relative Änderung der heißen Fläche: {hot_percent:+.1f} %. "
            "Für Temperaturen wird keine missverständliche Prozentwirkung ausgewiesen."
        )
    st.info(
        "Perzentile und Flächenkennzahlen beschreiben räumlich ausgedehnte Belastung und "
        "sind robuster als eine einzelne heißeste Rasterzelle. Das unveränderte globale "
        "Maximum bleibt deshalb trotzdem ausdrücklich sichtbar."
    )
