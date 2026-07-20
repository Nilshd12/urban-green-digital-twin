"""Human-readable compact terminal reporting for optimization results."""

from __future__ import annotations

import sys
from typing import ClassVar, TextIO

from urban_green_digital_twin.events import EventType, RunEvent
from urban_green_digital_twin.events.redaction import redact_event
from urban_green_digital_twin.optimization.models import OptimizationResult


class CompactOptimizationTerminalSink:
    """Print aggregated phase/round progress while JSONL retains every event."""

    _VISIBLE: ClassVar[frozenset[EventType]] = frozenset(
        {
            EventType.OPTIMIZATION_STARTED,
            EventType.BASELINE_EVALUATED,
            EventType.HEAT_ISLANDS_DETECTED,
            EventType.CANDIDATES_GENERATED,
            EventType.TREE_SELECTED,
            EventType.GREEDY_ROUND_COMPLETED,
            EventType.LOCAL_SEARCH_STARTED,
            EventType.LAYOUT_IMPROVED,
            EventType.OPTIMIZATION_COMPLETED,
            EventType.OPTIMIZATION_FAILED,
            EventType.ARTIFACTS_WRITTEN,
        }
    )

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stdout

    def emit(self, event: RunEvent) -> None:
        safe = redact_event(event)
        if safe.event_type not in self._VISIBLE:
            return
        metadata = safe.metadata
        values = [
            f"phase={safe.event_type.value}",
            f"status={safe.status.value}",
        ]
        for key in (
            "round",
            "evaluated_layouts",
            "rejected_candidates",
            "candidate_position",
            "tree_species",
            "current_score",
            "best_score",
            "selected_tree_count",
            "total_cost_units",
        ):
            if key in metadata:
                values.append(f"{key}={metadata[key]}")
        values.append(safe.task_summary or "-")
        self.stream.write(" ".join(values) + "\n")
        self.stream.flush()


def print_optimization_summary(result: OptimizationResult) -> None:
    """Print all requested final metrics without claiming real planning accuracy."""
    optimized = result.optimized_metrics
    print("Deterministischer Optimierer – keine KI-Agenten beteiligt")  # noqa: RUF001
    print("Synthetische Demonstration; keine reale stadtklimatische Planung.")
    print(
        f"Score: optimized={result.objective.total_score:.6f} "
        f"example={result.example_objective.total_score:.6f} baseline=0.000000"
    )
    for component in result.objective.components:
        print(
            f"  {component.name}: raw={component.absolute_improvement:+.6f} {component.unit} "
            f"normalized={component.normalized_improvement:+.6f} "
            f"weight={component.weight:.2f} contribution={component.weighted_score:+.6f}"
        )
    print(
        f"Soft penalties: concentration={result.objective.concentration_penalty:.6f} "
        f"cost={result.objective.cost_efficiency_penalty:.6f} "
        f"similarity={result.objective.similarity_penalty:.6f}"
    )
    print("Finale Bäume:")
    for tree in result.optimized_layout:
        print(
            f"  {tree.tree_id}: row={tree.position.row} col={tree.position.col} "
            f"species={tree.species.value}"
        )
    print(
        f"Kosten={result.total_cost_units:.0f}/{result.config.budget_units:.0f} "
        "synthetische Demonstrationseinheiten (keine Angebotspreise)"
    )
    print(
        "Optimierte Kennzahlen: "
        f"mean_12_18={optimized.mean_surface_temperature_12_18_c:.3f}°C "
        f"p95={optimized.surface_temperature_p95_c:.3f}°C "
        f"hot_area={optimized.maximum_hot_area_m2:.1f}m² "
        f"path_temperature={optimized.important_path_mean_surface_temperature_12_18_c:.3f}°C "
        f"path_shade={optimized.important_path_shade_fraction_12_18:.4f} "
        f"global_max={optimized.daily_max_temperature_c:.3f}°C"
    )
    print(
        f"Performance: total_ms={result.total_duration_ms:.2f} "
        f"jax_compile_ms={result.compile_duration_ms:.2f} "
        f"mean_evaluation_ms={result.mean_evaluation_duration_ms:.2f} "
        f"evaluated_layouts={result.evaluated_layout_count} "
        f"simulations={result.simulation_count} cache_hits={result.cache_hits} "
        f"rejected={len(result.rejected_candidates)}"
    )
