"""Streamlit controls for the deterministic optimizer only."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from pydantic import ValidationError

from urban_green_digital_twin.domain.enums import SimulationBackend, TreeSpecies
from urban_green_digital_twin.optimization.models import ObjectiveWeights, OptimizationConfig


@dataclass(frozen=True)
class OptimizationControlValues:
    config: OptimizationConfig | None
    start_clicked: bool
    reset_clicked: bool
    validation_error: str | None


def render_optimization_controls() -> OptimizationControlValues:
    """Render validated parameters and visibly enforce a weight sum of one."""
    st.subheader("Deterministischer Optimierer")
    st.caption(
        "Regel- und simulationsbasiert, reproduzierbar und ohne KI-Agenten. "
        "Kosten sind synthetische Demonstrationseinheiten, keine Angebotspreise."
    )
    first = st.columns(4)
    tree_count = first[0].number_input("Anzahl neuer Bäume", 1, 12, 6, key="opt-tree-count")
    budget = first[1].number_input(
        "Budget (Demonstrationseinheiten)", 2_500, 100_000, 30_000, 500, key="opt-budget"
    )
    backend = first[2].selectbox("Optimierungsbackend", ["jax", "numpy"], key="opt-backend")
    species = first[3].multiselect(
        "Erlaubte Baumarten",
        [item.value for item in TreeSpecies],
        default=[item.value for item in TreeSpecies],
        key="opt-species",
    )
    st.markdown("**Gewichte der Zielfunktion**")
    weights_columns = st.columns(4)
    weight_mean = weights_columns[0].number_input(
        "Mittel 12-18 Uhr", 0.0, 1.0, 0.30, 0.05, key="opt-weight-mean"
    )
    weight_p95 = weights_columns[1].number_input("P95", 0.0, 1.0, 0.25, 0.05, key="opt-weight-p95")
    weight_hot = weights_columns[2].number_input(
        "Heiße Fläche", 0.0, 1.0, 0.25, 0.05, key="opt-weight-hot"
    )
    weight_paths = weights_columns[3].number_input(
        "Wichtige Fußwege", 0.0, 1.0, 0.20, 0.05, key="opt-weight-paths"
    )
    weight_sum = float(weight_mean + weight_p95 + weight_hot + weight_paths)
    if abs(weight_sum - 1.0) <= 1e-6:
        st.success("Gewichtssumme: 1,00 – gültig")  # noqa: RUF001
    else:
        st.error(f"Gewichtssumme: {weight_sum:.2f} – erforderlich ist 1,00")  # noqa: RUF001
    advanced = st.columns(2)
    max_candidates = advanced[0].slider("Maximale Kandidaten", 6, 60, 60, key="opt-max-candidates")
    max_local = advanced[1].slider(
        "Maximale lokale Verbesserungsrunden", 0, 12, 12, key="opt-max-local"
    )
    config: OptimizationConfig | None = None
    error: str | None = None
    try:
        weights = ObjectiveWeights(
            mean_temperature=weight_mean,
            p95_temperature=weight_p95,
            hot_area=weight_hot,
            important_paths=weight_paths,
        )
        config = OptimizationConfig(
            tree_count=int(tree_count),
            budget_units=float(budget),
            backend=SimulationBackend(str(backend)),
            allowed_species=tuple(TreeSpecies(item) for item in species),
            weights=weights,
            max_candidates=max_candidates,
            max_local_rounds=max_local,
        )
    except (ValueError, ValidationError) as validation_error:
        error = str(validation_error)
    actions = st.columns(3)
    start = actions[0].button(
        "Optimierung starten",
        type="primary",
        disabled=config is None,
        use_container_width=True,
    )
    actions[1].button(
        "Optimierung abbrechen",
        disabled=True,
        help=(
            "Ein zuverlässiger Klickabbruch ist im synchronen lokalen "
            "Streamlit-Lauf nicht möglich; "
            "Terminalabbruch bleibt über Ctrl+C möglich."
        ),
        use_container_width=True,
    )
    reset = actions[2].button("Optimiertes Layout zurücksetzen", use_container_width=True)
    if error:
        st.warning(f"Optimierungskonfiguration ungültig: {error}")
    return OptimizationControlValues(config, start, reset, error)
