"""Mandatory demonstration disclaimer."""

import streamlit as st


def render_disclaimer() -> None:
    """Render the non-forecast warning on every result page."""
    st.markdown(
        '<div class="ugdt-banner"><strong>Demonstrationsmodell – keine reale '  # noqa: RUF001
        "stadtklimatische Prognose</strong><br>Gezeigt wird eine modellierte urbane "
        "Oberflächentemperatur auf ausschließlich synthetischen Daten.</div>",
        unsafe_allow_html=True,
    )
