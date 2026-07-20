"""Application title and permanent run metadata."""

import streamlit as st

from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import UrbanScenario


def render_header(
    settings: Settings,
    scenario: UrbanScenario,
    backend: SimulationBackend,
    run_id: str | None,
) -> None:
    """Render title, scope and metadata."""
    st.title("Urban Green Digital Twin")
    st.caption("Interaktive Darstellung der deterministischen Demonstrationssimulation")
    mode = settings.app_mode.value.upper()
    st.markdown(
        f'<div class="ugdt-meta"><strong>Modus:</strong> {mode} · '
        f"<strong>Backend:</strong> {backend.value.upper()} · "
        f"<strong>Szenario:</strong> {scenario.name} ({scenario.scenario_id}) · "
        f"<strong>Seed:</strong> {settings.random_seed} · "
        f"<strong>Run:</strong> {run_id or 'noch nicht gestartet'}</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Simulation und Referenzoptimierung sind deterministisch und regelbasiert. "
        "Agentenentscheidungen werden im separaten Agentenbereich ausgeführt.",
    )
