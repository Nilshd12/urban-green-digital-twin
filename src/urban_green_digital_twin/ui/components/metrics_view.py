"""Metric cards with explicit scope and units."""

import streamlit as st

from urban_green_digital_twin.domain.models import SimulationMetrics
from urban_green_digital_twin.ui.formatting import format_area, format_percent, format_temperature


def render_metrics(metrics: SimulationMetrics, *, label: str) -> None:
    """Render robust daily and 12-18 hour metrics with honest rounding."""
    st.subheader(f"Kennzahlen · {label}")
    first = st.columns(5)
    first[0].metric(
        "Mittlere modellierte Oberfläche",
        format_temperature(metrics.daily_mean_temperature_c),
        help="Mittel aller relevanten Nichtgebäudezellen und aller 25 Zeitpunkte.",
    )
    first[1].metric(
        "Maximum",
        format_temperature(metrics.daily_max_temperature_c),
        help="Höchster Einzelwert; wird angezeigt, aber nicht allein zur Bewertung verwendet.",
    )
    first[2].metric(
        "95. Temperaturperzentil", format_temperature(metrics.surface_temperature_p95_c)
    )
    first[3].metric(
        "99. Temperaturperzentil", format_temperature(metrics.surface_temperature_p99_c)
    )
    first[4].metric(
        "Stark hitzebelastete Fläche",
        format_area(metrics.maximum_hot_area_m2),
        help="Maximale relevante Fläche oberhalb der gewählten Hitzeschwelle.",
    )
    second = st.columns(4)
    second[0].metric(
        "Fußwege 12-18 Uhr",
        format_temperature(metrics.important_path_mean_surface_temperature_12_18_c),
    )
    second[1].metric(
        "Fußwegverschattung 12-18 Uhr",
        format_percent(metrics.important_path_shade_fraction_12_18),
    )
    second[2].metric("Bestandsbäume", str(metrics.existing_tree_count))
    second[3].metric("Zusätzliche Bäume", str(metrics.added_tree_count))
