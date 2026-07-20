"""Presentation of deterministic optimization results and trace."""

import streamlit as st

from urban_green_digital_twin.optimization.service import OptimizationRunData
from urban_green_digital_twin.ui.components.candidate_map import render_candidate_map
from urban_green_digital_twin.ui.components.comparison_view import render_comparison
from urban_green_digital_twin.ui.components.events_view import render_events
from urban_green_digital_twin.ui.components.metrics_view import render_metrics
from urban_green_digital_twin.visualization.comparison import build_difference_figure


def render_optimization_results(run: OptimizationRunData) -> None:
    """Render final layout, score, benchmark comparison, rejections and real trace."""
    result = run.result
    st.success(
        f"Optimierung abgeschlossen: Score {result.objective.total_score:.4f}, "
        f"Kosten {result.total_cost_units:.0f}/{result.config.budget_units:.0f} "
        "synthetische Demonstrationseinheiten."
    )
    st.dataframe(
        [
            {
                "Baum-ID": tree.tree_id,
                "Zeile": tree.position.row,
                "Spalte": tree.position.col,
                "Baumart": tree.species.value,
                "Kosten": result.config.tree_costs[tree.species],
            }
            for tree in result.optimized_layout
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Score-Bestandteile")
    st.dataframe(
        [
            {
                "Ziel": item.name,
                "Baseline": item.baseline_value,
                "Optimiert": item.layout_value,
                "Absolute Verbesserung": item.absolute_improvement,
                "Normalisiert": item.normalized_improvement,
                "Gewicht": item.weight,
                "Teilscore": item.weighted_score,
                "Einheit": item.unit,
            }
            for item in result.objective.components
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        f"Soft-Penalties separat: Konzentration {result.objective.concentration_penalty:.4f}, "
        f"Kosten {result.objective.cost_efficiency_penalty:.4f}, "
        f"Ähnlichkeit {result.objective.similarity_penalty:.4f}."
    )
    render_candidate_map(run)
    st.subheader("Differenz Optimierung minus Baseline")
    st.plotly_chart(
        build_difference_figure(
            run.scenario,
            run.baseline_result,
            run.optimized_result,
            time_index=18,
            animate=False,
        ),
        use_container_width=True,
    )
    render_metrics(result.baseline_metrics, label="Baseline")
    render_metrics(result.example_layout_metrics, label="Festes Beispiel-Layout")
    render_metrics(result.optimized_metrics, label="Optimiertes Layout")
    render_comparison(result.baseline_metrics, result.optimized_metrics)
    st.subheader("Abgelehnte Kandidaten und Gründe")
    st.dataframe(
        [
            {
                "Kandidat": item.candidate_id,
                "Position": f"({item.position.row}, {item.position.col})",
                "Art": item.species.value if item.species else "-",
                "Runde": item.round_no,
                "Code": item.reason_code,
                "Grund": item.reason_de,
            }
            for item in result.rejected_candidates
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Optimierungstrace")
    st.dataframe(
        [item.model_dump(mode="json") for item in result.trace.iterations],
        hide_index=True,
        use_container_width=True,
    )
    render_events(run.events)
