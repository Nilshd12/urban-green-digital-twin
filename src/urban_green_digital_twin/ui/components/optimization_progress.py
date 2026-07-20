"""Live progress projection from real deterministic optimization events."""

from __future__ import annotations

import streamlit as st

from urban_green_digital_twin.events import EventType, RunEvent


class OptimizationProgressView:
    """Mutable Streamlit placeholders updated by the event callback."""

    def __init__(self, tree_count: int) -> None:
        self.tree_count = tree_count
        self.status = st.status("Optimierung wird vorbereitet …", expanded=True)
        self.progress = st.progress(0.0)
        self.summary = st.empty()
        self.selected: list[tuple[int, int]] = []

    def update(self, event: RunEvent) -> None:
        metadata = event.metadata
        round_no = int(metadata.get("round", 0))
        if event.event_type is EventType.TREE_SELECTED:
            raw = metadata.get("candidate_position")
            if isinstance(raw, list) and len(raw) == 2:
                self.selected.append((int(raw[0]), int(raw[1])))
        fraction = min(1.0, len(self.selected) / self.tree_count)
        if event.event_type is EventType.OPTIMIZATION_COMPLETED:
            fraction = 1.0
            self.status.update(label="Optimierung abgeschlossen", state="complete")
        else:
            self.status.update(label=event.task_summary or event.event_type.value)
        self.progress.progress(fraction)
        self.summary.write(
            {
                "Phase": event.event_type.value,
                "Runde": round_no,
                "Bewertete Layouts": metadata.get("evaluated_layouts", "-"),
                "Verworfene Kandidaten": metadata.get("rejected_candidates", "-"),
                "Bester Score": metadata.get("best_score", "-"),
                "Gewählte Positionen": self.selected,
            }
        )
