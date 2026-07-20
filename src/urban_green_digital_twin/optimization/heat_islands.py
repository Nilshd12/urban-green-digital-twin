"""Deterministic connected-component detection for modeled hot areas."""

from __future__ import annotations

from collections import deque

import numpy as np

from urban_green_digital_twin.domain.models import GridPosition, SimulationResult, UrbanScenario
from urban_green_digital_twin.optimization.models import HeatIsland


def detect_heat_islands(
    scenario: UrbanScenario,
    result: SimulationResult,
    *,
    threshold_c: float,
    connectivity: int = 8,
    max_results: int = 20,
) -> tuple[HeatIsland, ...]:
    """Detect connected cells above threshold at the peak-mean timestamp."""
    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be 4 or 8")
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    index = max(
        range(len(result.metrics.time_series)),
        key=lambda item: result.metrics.time_series[item].mean_temperature_c,
    )
    values = result.temperatures_c[index]
    relevant = np.asarray(scenario.relevant_outdoor_mask, dtype=bool)
    hot = (values >= threshold_c) & relevant
    visited = np.zeros(hot.shape, dtype=bool)
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    components: list[list[tuple[int, int]]] = []
    for start_row, start_col in np.argwhere(hot):
        if visited[start_row, start_col]:
            continue
        queue = deque([(int(start_row), int(start_col))])
        visited[start_row, start_col] = True
        component: list[tuple[int, int]] = []
        while queue:
            row, col = queue.popleft()
            component.append((row, col))
            for dr, dc in offsets:
                nr, nc = row + dr, col + dc
                if (
                    0 <= nr < scenario.height
                    and 0 <= nc < scenario.width
                    and hot[nr, nc]
                    and not visited[nr, nc]
                ):
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        components.append(component)
    ordered = sorted(
        components,
        key=lambda cells: (
            -max(float(values[row, col]) for row, col in cells),
            -len(cells),
            min(cells),
        ),
    )[:max_results]
    islands: list[HeatIsland] = []
    for number, cells in enumerate(ordered, start=1):
        rows = [cell[0] for cell in cells]
        cols = [cell[1] for cell in cells]
        temperatures = [float(values[row, col]) for row, col in cells]
        centroid = min(
            cells,
            key=lambda cell: (
                abs(cell[0] - sum(rows) / len(rows)) + abs(cell[1] - sum(cols) / len(cols)),
                cell,
            ),
        )
        islands.append(
            HeatIsland(
                island_id=f"heat-island-{number:02d}",
                cell_count=len(cells),
                area_m2=len(cells) * scenario.cell_size_m**2,
                peak_temperature_c=max(temperatures),
                mean_temperature_c=sum(temperatures) / len(temperatures),
                centroid=GridPosition(row=centroid[0], col=centroid[1]),
                row_min=min(rows),
                row_max=max(rows),
                col_min=min(cols),
                col_max=max(cols),
                cells=tuple(GridPosition(row=row, col=col) for row, col in sorted(cells)),
            )
        )
    return tuple(islands)
