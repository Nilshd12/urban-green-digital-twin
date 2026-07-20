"""Pure shadow-layer helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from urban_green_digital_twin.visualization.colors import SHADOW_SCALE


def shadow_heatmap(
    values: np.ndarray,
    x_m: Sequence[float],
    y_m: Sequence[float],
    *,
    name: str,
    opacity: float = 1.0,
    showscale: bool = True,
) -> go.Heatmap:
    """Build a bounded shadow heatmap with a stable 0..1 legend."""
    return go.Heatmap(
        z=np.asarray(values),
        x=tuple(x_m),
        y=tuple(y_m),
        zmin=0,
        zmax=1,
        colorscale=SHADOW_SCALE,
        opacity=opacity,
        name=name,
        showscale=showscale,
        colorbar={"title": "Schattenanteil"},
        hovertemplate=f"{name}: %{{z:.2f}}<extra></extra>",
    )
