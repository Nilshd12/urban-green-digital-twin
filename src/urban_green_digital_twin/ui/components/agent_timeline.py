"""Chronological agent-event timeline loaded from JSONL."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from urban_green_digital_twin.events import RunEvent


def render_agent_timeline(events: Sequence[RunEvent]) -> None:
    st.markdown("#### Chronologische Agenten-Timeline")
    rows = [
        {
            "Nr.": event.sequence_no,
            "Agent": event.agent_name or "system",
            "Typ": event.event_type.value,
            "Status": event.status.value,
            "Phase": event.workflow_phase or "-",
            "Zusammenfassung": event.task_summary or event.decision_summary or "-",
            "Tool": event.tool_name or "-",
        }
        for event in events
    ]
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.caption("Noch keine Ereignisse.")
