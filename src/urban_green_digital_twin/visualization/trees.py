"""Tree marker and coordinate transformations."""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from urban_green_digital_twin.domain.models import TreePlacement, TreeSpeciesProperties


def tree_position_m(tree: TreePlacement, cell_size_m: float) -> tuple[float, float]:
    """Return x/y cell-center coordinates without transposition."""
    return (
        (tree.position.col + 0.5) * cell_size_m,
        (tree.position.row + 0.5) * cell_size_m,
    )


def tree_trace(
    trees: Sequence[TreePlacement],
    catalog: Sequence[TreeSpeciesProperties],
    cell_size_m: float,
    *,
    additional: bool,
) -> go.Scatter:
    """Build a marker trace distinguishing existing and fixed-layout trees."""
    properties = {item.species: item for item in catalog}
    positions = [tree_position_m(tree, cell_size_m) for tree in trees]
    hover = []
    for tree in trees:
        item = properties[tree.species]
        hover.append(
            f"{tree.tree_id}<br>Art: {tree.species.value}<br>"
            f"Kronenradius: {item.canopy_radius_m:.1f} m<br>Höhe: {item.height_m:.1f} m<br>"
            f"Herkunft: {'zusätzliches Beispiel-Layout' if additional else 'Bestand'}"
        )
    return go.Scatter(
        x=[position[0] for position in positions],
        y=[position[1] for position in positions],
        mode="markers",
        marker={
            "size": 13 if additional else 11,
            "color": "#ffe066" if additional else "#14532d",
            "line": {"color": "#5c3b00" if additional else "#ffffff", "width": 2},
            "symbol": "diamond" if additional else "circle",
        },
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        name="Zusätzliche Bäume" if additional else "Bestandsbäume",
    )
