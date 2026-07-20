"""Framework-free metrics for relevant outdoor cells and important paths."""

from __future__ import annotations

import numpy as np

from urban_green_digital_twin.domain.models import (
    SimulationInput,
    SimulationMetrics,
    TimeStepMetrics,
)


def calculate_metrics(
    request: SimulationInput,
    temperatures_c: np.ndarray,
    shadows: np.ndarray,
    comparison_temperatures_c: np.ndarray | None = None,
    influenced_cells_mask: np.ndarray | None = None,
) -> SimulationMetrics:
    """Calculate time-resolved and daily summary values excluding buildings."""
    relevant = np.asarray(request.scenario.relevant_outdoor_mask, dtype=bool)
    paths = np.asarray(request.scenario.important_path_mask, dtype=bool) & relevant
    if not relevant.any() or not paths.any():
        raise ValueError("scenario requires relevant outdoor and important path cells")
    cell_area = request.scenario.cell_size_m**2
    rows: list[TimeStepMetrics] = []
    for index, hour in enumerate(request.weather.hours):
        values = temperatures_c[index][relevant]
        path_values = temperatures_c[index][paths]
        hot_count = int(np.count_nonzero(values >= request.config.hot_threshold_c))
        rows.append(
            TimeStepMetrics(
                hour=hour,
                mean_temperature_c=float(np.mean(values)),
                max_temperature_c=float(np.max(values)),
                min_temperature_c=float(np.min(values)),
                hot_area_fraction=float(hot_count / values.size),
                hot_area_m2=float(hot_count * cell_area),
                important_path_mean_temperature_c=float(np.mean(path_values)),
                important_path_max_temperature_c=float(np.max(path_values)),
                important_path_shade_fraction=float(np.mean(shadows[index][paths])),
            )
        )
    means = np.asarray([row.mean_temperature_c for row in rows])
    maxima = np.asarray([row.max_temperature_c for row in rows])
    peak_mean_index = int(np.argmax(means))
    peak_local_index = int(np.argmax(maxima))
    cooling_max = 0.0
    cooling_average = 0.0
    cooling_p95 = 0.0
    influenced_cooling_average = 0.0
    hot_area_change = 0.0
    if comparison_temperatures_c is not None:
        if comparison_temperatures_c.shape != temperatures_c.shape:
            raise ValueError("comparison temperature shape differs")
        cooling = comparison_temperatures_c[:, relevant] - temperatures_c[:, relevant]
        cooling_max = float(np.max(cooling))
        cooling_average = float(np.mean(cooling))
        cooling_p95 = float(np.percentile(cooling, 95))
        comparison_hot = (
            np.max(
                np.count_nonzero(
                    comparison_temperatures_c[:, relevant] >= request.config.hot_threshold_c,
                    axis=1,
                )
            )
            * cell_area
        )
        hot_area_change = float(max(row.hot_area_m2 for row in rows) - comparison_hot)
        if influenced_cells_mask is not None:
            influenced = np.asarray(influenced_cells_mask, dtype=bool) & relevant
            if influenced.any():
                influenced_cooling_average = float(
                    np.mean(
                        comparison_temperatures_c[:, influenced] - temperatures_c[:, influenced]
                    )
                )
    hours = np.asarray(request.weather.hours)
    afternoon = (hours >= 12.0) & (hours <= 18.0)
    relevant_values = temperatures_c[:, relevant]
    maximum_hot_area = max(row.hot_area_m2 for row in rows)
    return SimulationMetrics(
        time_series=tuple(rows),
        peak_mean_hour=rows[peak_mean_index].hour,
        peak_mean_temperature_c=rows[peak_mean_index].mean_temperature_c,
        peak_local_hour=rows[peak_local_index].hour,
        peak_local_temperature_c=rows[peak_local_index].max_temperature_c,
        daily_mean_temperature_c=float(np.mean(temperatures_c[:, relevant])),
        daily_max_temperature_c=float(np.max(temperatures_c[:, relevant])),
        daily_min_temperature_c=float(np.min(temperatures_c[:, relevant])),
        surface_temperature_p95_c=float(np.percentile(relevant_values, 95)),
        surface_temperature_p99_c=float(np.percentile(relevant_values, 99)),
        mean_surface_temperature_12_18_c=float(np.mean(temperatures_c[afternoon][:, relevant])),
        maximum_hot_area_m2=maximum_hot_area,
        maximum_hot_area_fraction=float(max(row.hot_area_fraction for row in rows)),
        hot_area_change_vs_baseline_m2=hot_area_change,
        cooling_effect_p95_c=cooling_p95,
        mean_cooling_in_influenced_cells_c=influenced_cooling_average,
        important_path_mean_surface_temperature_12_18_c=float(
            np.mean(temperatures_c[afternoon][:, paths])
        ),
        important_path_shade_fraction_12_18=float(np.mean(shadows[afternoon][:, paths])),
        final_mean_temperature_c=rows[-1].mean_temperature_c,
        final_max_temperature_c=rows[-1].max_temperature_c,
        final_min_temperature_c=rows[-1].min_temperature_c,
        maximum_cooling_effect_c=cooling_max,
        average_cooling_effect_c=cooling_average,
        existing_tree_count=len(request.scenario.existing_trees),
        added_tree_count=len(request.additional_trees),
    )
