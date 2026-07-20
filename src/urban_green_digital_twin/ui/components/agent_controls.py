"""Streamlit controls that only construct worker arguments."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class AgentControlValues:
    mode: str
    workflow: str
    request: str
    tree_count: int
    budget: float
    max_revisions: int
    allowed_species: tuple[str, ...]
    weights: tuple[float, float, float, float]
    start: bool
    cancel: bool
    reset: bool


def render_agent_controls() -> AgentControlValues:
    """Render validated presentation controls without running an agent."""
    st.subheader("Agentenplanung")
    mode = st.radio(
        "Agentenmodus",
        ["demo", "live"],
        format_func=lambda item: (
            "deterministischer Fallback-Demomodus" if item == "demo" else "Live mit Gemini"
        ),
        horizontal=True,
        key="agent-mode",
    )
    if mode == "demo":
        st.warning("Fallback-Demomodus – keine Live-LLM-Ausführung")  # noqa: RUF001
    else:
        st.info("LIVE – Gemini/ADK; Fehler führen nicht zu einem Demo-Fallback.")  # noqa: RUF001
    workflow = st.radio(
        "Workflow",
        ["guided", "free"],
        format_func=lambda item: "geführter Aha-Fall" if item == "guided" else "freie Planung",
        horizontal=True,
        key="agent-workflow",
    )
    if workflow == "guided":
        st.caption(
            "Der erste Entwurf wurde absichtlich fehlerhaft vorbereitet, um die unabhängige "
            "Audit- und Korrekturschleife zu demonstrieren."
        )
    request = st.text_area(
        "Nutzerauftrag",
        "Plane sechs synthetische Baumstandorte und halte Budget, Wege, Leitungen "
        "und Abstände ein.",
        max_chars=2000,
        key="agent-request",
    )
    left, right = st.columns(2)
    with left:
        tree_count = st.number_input(
            "Baumanzahl", min_value=1, max_value=30, value=6, key="agent-tree-count"
        )
        budget = st.number_input(
            "Budget (synthetisch)", min_value=2500, value=30000, step=500, key="agent-budget"
        )
    with right:
        max_revisions = st.number_input(
            "Maximale Korrekturrunden", min_value=0, max_value=2, value=2, key="agent-revisions"
        )
        species = st.multiselect(
            "Erlaubte Baumarten",
            ["SMALL", "MEDIUM", "LARGE"],
            default=["SMALL", "MEDIUM", "LARGE"],
            key="agent-species",
        )
    with st.expander("Zielfunktionsgewichte"):
        weights = (
            st.number_input("Mittel 12-18 Uhr", 0.0, 1.0, 0.30, 0.05, key="agent-w-mean"),
            st.number_input("P95", 0.0, 1.0, 0.25, 0.05, key="agent-w-p95"),
            st.number_input("Heiße Fläche", 0.0, 1.0, 0.25, 0.05, key="agent-w-hot"),
            st.number_input("Wichtige Wege", 0.0, 1.0, 0.20, 0.05, key="agent-w-path"),
        )
        st.caption(f"Summe: {sum(weights):.2f} (erforderlich: 1.00)")
    actions = st.columns(3)
    start = actions[0].button(
        "Agentenlauf starten",
        disabled=abs(sum(weights) - 1.0) > 1e-6 or not species or not request.strip(),
        key="agent-start",
    )
    cancel = actions[1].button("Abbrechen", key="agent-cancel")
    reset = actions[2].button("Zurücksetzen", key="agent-reset")
    return AgentControlValues(
        mode=mode,
        workflow=workflow,
        request=request,
        tree_count=int(tree_count),
        budget=float(budget),
        max_revisions=int(max_revisions),
        allowed_species=tuple(species),
        weights=tuple(float(item) for item in weights),
        start=start,
        cancel=cancel,
        reset=reset,
    )
