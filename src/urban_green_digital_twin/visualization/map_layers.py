"""Pure construction of oriented, animated synthetic raster maps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import plotly.graph_objects as go

from urban_green_digital_twin.domain.enums import MaterialType
from urban_green_digital_twin.domain.models import SimulationResult, TreePlacement, UrbanScenario
from urban_green_digital_twin.visualization.colors import MATERIAL_COLORS
from urban_green_digital_twin.visualization.shadows import shadow_heatmap
from urban_green_digital_twin.visualization.temperature import (
    animation_controls,
    temperature_heatmap,
)
from urban_green_digital_twin.visualization.trees import tree_trace

MapMode = Literal["temperature", "materials", "building_shadow", "tree_shadow", "combined_shadow"]


def axis_centers(scenario: UrbanScenario) -> tuple[np.ndarray, np.ndarray]:
    """Return x for columns and y for rows in cell-center metres."""
    x_m = (np.arange(scenario.width, dtype=float) + 0.5) * scenario.cell_size_m
    y_m = (np.arange(scenario.height, dtype=float) + 0.5) * scenario.cell_size_m
    return x_m, y_m


def material_codes(scenario: UrbanScenario) -> np.ndarray:
    """Map materials to stable enum-order codes without transposing the raster."""
    codes = {material: index for index, material in enumerate(MaterialType)}
    return np.asarray([[codes[cell] for cell in row] for row in scenario.material_grid])


def map_mask(scenario: UrbanScenario, name: str) -> np.ndarray:
    """Return one validated map overlay mask by stable UI name."""
    allowed = {
        "important_paths": scenario.important_path_mask,
        "normal_paths": scenario.normal_path_mask,
        "plantable": scenario.plantable_mask,
        "utilities": scenario.utility_protection_mask,
        "restricted": scenario.restricted_mask,
        "buildings": np.asarray(scenario.building_height_m) > 0,
    }
    if name not in allowed:
        raise ValueError(f"unknown map mask: {name}")
    result = np.asarray(allowed[name], dtype=bool)
    if result.shape != (scenario.height, scenario.width):
        raise ValueError(f"map mask {name} has invalid shape")
    return result


def _hover_data(
    scenario: UrbanScenario,
    result: SimulationResult,
    time_index: int,
    additional_trees: Sequence[TreePlacement],
) -> np.ndarray:
    tree_cells = {
        (tree.position.row, tree.position.col): f"Baum: {tree.tree_id} (Bestand)"
        for tree in scenario.existing_trees
    }
    tree_cells.update(
        {
            (tree.position.row, tree.position.col): f"Baum: {tree.tree_id} (zusätzlich)"
            for tree in additional_trees
        }
    )
    data = np.empty((scenario.height, scenario.width, 8), dtype=object)
    for row in range(scenario.height):
        for col in range(scenario.width):
            masks = []
            if scenario.important_path_mask[row][col]:
                masks.append("wichtiger Fußweg")
            if scenario.normal_path_mask[row][col]:
                masks.append("Weg")
            if scenario.plantable_mask[row][col]:
                masks.append("Pflanzfläche")
            if scenario.utility_protection_mask[row][col]:
                masks.append("Leitungsschutzzone")
            if scenario.restricted_mask[row][col]:
                masks.append("Sperrfläche")
            if (row, col) in tree_cells:
                masks.append(tree_cells[(row, col)])
            data[row, col] = (
                row,
                col,
                (col + 0.5) * scenario.cell_size_m,
                (row + 0.5) * scenario.cell_size_m,
                scenario.material_grid[row][col].value,
                float(result.combined_shadow_fraction[time_index, row, col]),
                ", ".join(masks) or "keine Zusatzmaske",
                float(result.temperatures_c[time_index, row, col]),
            )
    return data


def _material_heatmap(
    scenario: UrbanScenario,
    customdata: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
) -> go.Heatmap:
    materials = tuple(MaterialType)
    scale: list[list[object]] = []
    denominator = max(1, len(materials) - 1)
    for index, material in enumerate(materials):
        start = max(0.0, (index - 0.49) / denominator)
        end = min(1.0, (index + 0.49) / denominator)
        scale.extend([[start, MATERIAL_COLORS[material]], [end, MATERIAL_COLORS[material]]])
    return go.Heatmap(
        z=material_codes(scenario),
        x=x_m,
        y=y_m,
        customdata=customdata,
        zmin=0,
        zmax=denominator,
        colorscale=scale,
        colorbar={
            "title": "Material",
            "tickvals": list(range(len(materials))),
            "ticktext": [m.value for m in materials],
        },
        name="Materialtypen",
        hovertemplate=(
            "Raster (%{customdata[0]}, %{customdata[1]})<br>"
            "Position %{customdata[2]:.1f} m / %{customdata[3]:.1f} m<br>"
            "Material: %{customdata[4]}<br>"
            "Modellierte Oberfläche: %{customdata[7]:.1f} °C<br>"
            "Schatten: %{customdata[5]:.2f}<br>"
            "%{customdata[6]}<extra></extra>"
        ),
    )


def build_scenario_figure(scenario: UrbanScenario) -> go.Figure:
    """Render the validated synthetic material map before any simulation exists."""
    x_m, y_m = axis_centers(scenario)
    customdata = np.empty((scenario.height, scenario.width, 8), dtype=object)
    for row in range(scenario.height):
        for col in range(scenario.width):
            customdata[row, col] = (
                row,
                col,
                (col + 0.5) * scenario.cell_size_m,
                (row + 0.5) * scenario.cell_size_m,
                scenario.material_grid[row][col].value,
                0.0,
                "Szenarioansicht vor Simulationsstart",
                None,
            )
    figure = go.Figure(data=[_material_heatmap(scenario, customdata, x_m, y_m)])
    figure.update_layout(
        title=f"{scenario.name} · synthetische Materialkarte",
        height=650,
        margin={"l": 50, "r": 40, "t": 65, "b": 50},
    )
    figure.update_xaxes(title="x / Ost-West (m; Spalten)")
    figure.update_yaxes(title="y / Süd-Nord (m; row 0 unten)", scaleanchor="x", scaleratio=1)
    return figure


def _primary_trace(
    mode: MapMode,
    scenario: UrbanScenario,
    result: SimulationResult,
    index: int,
    customdata: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    color_range: tuple[float, float],
) -> go.BaseTraceType:
    if mode == "temperature":
        return temperature_heatmap(result.temperatures_c[index], x_m, y_m, customdata, color_range)
    if mode == "materials":
        return _material_heatmap(scenario, customdata, x_m, y_m)
    fields = {
        "building_shadow": (result.building_shadow_fraction, "Gebäudeschatten"),
        "tree_shadow": (result.tree_shadow_fraction, "Baumschatten"),
        "combined_shadow": (result.combined_shadow_fraction, "Gesamtschatten"),
    }
    values, label = fields[mode]
    trace = shadow_heatmap(values[index], x_m, y_m, name=label)
    trace.customdata = customdata
    trace.hovertemplate = (
        "Raster (%{customdata[0]}, %{customdata[1]})<br>"
        "Position %{customdata[2]:.1f} m / %{customdata[3]:.1f} m<br>"
        "Material: %{customdata[4]}<br>"
        "Modellierte Oberfläche: %{customdata[7]:.1f} °C<br>"
        f"{label}: %{{z:.2f}}<br>%{{customdata[6]}}<extra></extra>"
    )
    return trace


def _overlay_trace(
    mask: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    name: str,
    color: str,
    opacity: float,
) -> go.Heatmap:
    z = np.where(mask, 1.0, np.nan)
    return go.Heatmap(
        z=z,
        x=x_m,
        y=y_m,
        zmin=0,
        zmax=1,
        colorscale=[[0, color], [1, color]],
        opacity=opacity,
        showscale=False,
        showlegend=True,
        name=name,
        hoverinfo="skip",
    )


def build_map_figure(
    scenario: UrbanScenario,
    result: SimulationResult,
    additional_trees: Sequence[TreePlacement] = (),
    *,
    mode: MapMode = "temperature",
    time_index: int = 0,
    overlays: Sequence[str] = ("important_paths", "buildings", "trees"),
    color_range: tuple[float, float] | None = None,
    animate: bool = True,
) -> go.Figure:
    """Build an oriented map with optional masks, tree markers and Plotly frames."""
    if not 0 <= time_index < len(result.hours):
        raise ValueError("time_index is outside the result time axis")
    x_m, y_m = axis_centers(scenario)
    resolved_range = color_range or (
        float(np.percentile(result.temperatures_c, 2)),
        float(np.percentile(result.temperatures_c, 98)),
    )
    customdata = _hover_data(scenario, result, time_index, additional_trees)
    figure = go.Figure(
        data=[
            _primary_trace(mode, scenario, result, time_index, customdata, x_m, y_m, resolved_range)
        ]
    )
    overlay_definitions = {
        "important_paths": ("Wichtige Fußwege", "#00d4ff", 0.28),
        "normal_paths": ("Weitere Wege", "#f8fafc", 0.20),
        "plantable": ("Pflanzflächen", "#7CFC00", 0.18),
        "utilities": ("Leitungsschutzzonen", "#ff8c00", 0.30),
        "restricted": ("Sperrflächen", "#c026d3", 0.32),
        "buildings": ("Gebäude", "#111827", 0.42),
    }
    for overlay in overlays:
        if overlay in overlay_definitions:
            label, color, opacity = overlay_definitions[overlay]
            figure.add_trace(
                _overlay_trace(map_mask(scenario, overlay), x_m, y_m, label, color, opacity)
            )
    if "trees" in overlays:
        figure.add_trace(
            tree_trace(
                scenario.existing_trees,
                scenario.tree_species,
                scenario.cell_size_m,
                additional=False,
            )
        )
        if additional_trees:
            figure.add_trace(
                tree_trace(
                    additional_trees,
                    scenario.tree_species,
                    scenario.cell_size_m,
                    additional=True,
                )
            )
    if animate:
        figure.frames = tuple(
            go.Frame(
                name=f"time-{index}",
                data=[
                    _primary_trace(
                        mode,
                        scenario,
                        result,
                        index,
                        _hover_data(scenario, result, index, additional_trees),
                        x_m,
                        y_m,
                        resolved_range,
                    )
                ],
                traces=[0],
            )
            for index in range(len(result.hours))
        )
        steps, menu = animation_controls(result.hours)
        figure.update_layout(
            sliders=[
                {"active": time_index, "currentvalue": {"prefix": "Uhrzeit: "}, "steps": steps}
            ],
            updatemenus=[menu],
        )
    hour = result.hours[time_index]
    figure.update_layout(
        title=f"{scenario.name} · {hour:04.1f} Uhr · synthetisches Raster",
        height=700,
        margin={"l": 50, "r": 40, "t": 65, "b": 90 if animate else 50},
        legend={"orientation": "h", "y": 1.08},
        hovermode="closest",
    )
    figure.update_xaxes(
        title="x / Ost-West (m; Spalten)", range=[0, scenario.width * scenario.cell_size_m]
    )
    figure.update_yaxes(
        title="y / Süd-Nord (m; row 0 unten)",
        range=[0, scenario.height * scenario.cell_size_m],
        scaleanchor="x",
        scaleratio=1,
    )
    return figure
