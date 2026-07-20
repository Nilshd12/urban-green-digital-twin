"""Pure Plotly candidate, rejection and final-layout marker overlays."""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from urban_green_digital_twin.domain.models import TreePlacement
from urban_green_digital_twin.optimization.models import CandidateCell, RejectedCandidate


def candidate_traces(
    candidates: Sequence[CandidateCell],
    rejected: Sequence[RejectedCandidate],
    final_layout: Sequence[TreePlacement],
    cell_size_m: float,
) -> tuple[go.Scatter, ...]:
    """Return visually and textually distinct markers for optimization states."""
    traces: list[go.Scatter] = []
    if candidates:
        traces.append(
            go.Scatter(
                x=[(item.position.col + 0.5) * cell_size_m for item in candidates],
                y=[(item.position.row + 0.5) * cell_size_m for item in candidates],
                mode="markers",
                marker={"symbol": "circle-open", "color": "#0891b2", "size": 8},
                text=[
                    f"{item.candidate_id}<br>Vorscore {item.score.total:.3f}" for item in candidates
                ],
                hovertemplate="%{text}<extra></extra>",
                name="Vorausgewählte Kandidaten",
            )
        )
    unique_rejected = {(item.position.row, item.position.col): item for item in rejected}
    if unique_rejected:
        values = list(unique_rejected.values())
        traces.append(
            go.Scatter(
                x=[(item.position.col + 0.5) * cell_size_m for item in values],
                y=[(item.position.row + 0.5) * cell_size_m for item in values],
                mode="markers",
                marker={"symbol": "x", "color": "#b91c1c", "size": 9},
                text=[f"Abgelehnt: {item.reason_code}<br>{item.reason_de}" for item in values],
                hovertemplate="%{text}<extra></extra>",
                name="Abgelehnte Kandidaten",
            )
        )
    if final_layout:
        traces.append(
            go.Scatter(
                x=[(item.position.col + 0.5) * cell_size_m for item in final_layout],
                y=[(item.position.row + 0.5) * cell_size_m for item in final_layout],
                mode="markers",
                marker={
                    "symbol": "star",
                    "color": "#166534",
                    "line": {"color": "#ffffff", "width": 1},
                    "size": 15,
                },
                text=[f"Final: {item.tree_id}<br>{item.species.value}" for item in final_layout],
                hovertemplate="%{text}<extra></extra>",
                name="Final ausgewählte Positionen",
            )
        )
    return tuple(traces)
