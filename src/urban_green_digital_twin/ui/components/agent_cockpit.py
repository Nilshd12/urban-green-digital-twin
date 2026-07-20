"""Four-card agent status projection from persisted events."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from urban_green_digital_twin.events import RunEvent

AGENTS = (
    ("coordinator", "Coordinator"),
    ("urban_planner", "Urban Planner"),
    ("auditor", "Auditor"),
    ("climate_analyst", "Climate Analyst"),
)


def render_agent_cockpit(events: Sequence[RunEvent]) -> None:
    st.markdown("#### Agenten-Cockpit")
    columns = st.columns(4)
    for column, (key, label) in zip(columns, AGENTS, strict=True):
        own = [event for event in events if event.agent_name == key]
        last = own[-1] if own else None
        tools = [event for event in own if event.tool_name]
        tool_count = sum(event.event_type.value == "tool_call_started" for event in tools)
        with column.container(border=True):
            st.markdown(f"**{label}**")
            st.write(f"Status: {last.status.value if last else 'wartet'}")
            st.caption(last.task_summary if last and last.task_summary else "Noch keine Aufgabe")
            st.write(f"Letztes Tool: {tools[-1].tool_name if tools else '-'}")
            st.write(f"Tool-Aufrufe: {tool_count}")
            st.write(f"Ergebnis: {last.event_type.value if last else 'offen'}")
