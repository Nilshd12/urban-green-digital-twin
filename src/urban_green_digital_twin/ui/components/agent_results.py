"""Persisted planner, audit, tool and final-result projection."""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st


def _read(path: Path, default: object) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def render_agent_results(output: Path) -> None:
    proposals = _read(output / "planner_proposals.json", [])
    audits = _read(output / "audit_reports.json", [])
    final = _read(output / "coordinator_final_decision.json", {})
    comparison = _read(output / "reference_comparison.json", {})
    if proposals:
        st.markdown("#### Planner-Versionen und Kartenstatus")
        figure = go.Figure()
        first = proposals[0]
        last = proposals[-1]
        rejected = {
            (item["row"], item["col"])
            for report in audits
            for item in report.get("rejected_positions", [])
        }
        layers = [
            ("vorgeschlagen", first["trees"], "circle", "#2563eb"),
            (
                "vom Auditor abgelehnt",
                [
                    tree
                    for tree in first["trees"]
                    if (tree["position"]["row"], tree["position"]["col"]) in rejected
                ],
                "x",
                "#b91c1c",
            ),
            ("korrigiert/final freigegeben", last["trees"], "star", "#15803d"),
        ]
        for name, trees, symbol, color in layers:
            if trees:
                figure.add_scatter(
                    x=[(tree["position"]["col"] + 0.5) * 2 for tree in trees],
                    y=[(tree["position"]["row"] + 0.5) * 2 for tree in trees],
                    mode="markers",
                    marker={"symbol": symbol, "size": 14, "color": color},
                    name=name,
                    text=[f"{tree['tree_id']} · {tree['species']}" for tree in trees],
                )
        figure.update_layout(
            height=430,
            xaxis_title="x / Spalte (m)",
            yaxis_title="y / Zeile (m)",
            yaxis={"scaleanchor": "x", "scaleratio": 1},
        )
        st.plotly_chart(figure, use_container_width=True)
    if audits:
        warnings = [finding for report in audits for finding in report.get("violations", [])]
        if warnings:
            st.warning(f"Auditor-Warnungen: {len(warnings)} echte Constraint-Befunde")
            st.dataframe(warnings, use_container_width=True, hide_index=True)
    if comparison:
        st.markdown("#### Analystenvergleich")
        st.json(comparison, expanded=False)
    if final:
        st.success(f"Finale Coordinator-Entscheidung: {final.get('decision_summary', '-')}")
