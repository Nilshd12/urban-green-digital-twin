"""Local command-line entry point for deterministic baseline and fixed-layout runs."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import ValidationError

from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import SimulationConfig, SimulationInput
from urban_green_digital_twin.events import (
    CompositeEventSink,
    EventError,
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.persistence import save_result
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout
from urban_green_digital_twin.simulation import generate_weather, run_simulation


def build_parser() -> argparse.ArgumentParser:
    """Build the portable simulation command parser."""
    parser = argparse.ArgumentParser(
        prog="urban-green-simulate",
        description="Run the synthetic modeled urban surface-temperature simulation locally.",
    )
    parser.add_argument("--scenario", type=Path, required=True, help="Synthetic scenario JSON")
    parser.add_argument("--layout", type=Path, help="Optional fixed tree-layout JSON")
    parser.add_argument(
        "--backend",
        choices=[item.value for item in SimulationBackend],
        default=SimulationBackend.JAX.value,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--compare-to", type=Path, help="Baseline run directory")
    return parser


def _comparison_temperatures(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    artifact = path / "temperatures.npz"
    if not artifact.is_file():
        raise FileNotFoundError(f"comparison artifact not found: {artifact}")
    with np.load(artifact) as payload:
        return np.asarray(payload["temperatures_c"], dtype=np.float32)


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists; use --overwrite: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def _print_summary(result: object, comparison_directory: Path | None = None) -> None:
    from urban_green_digital_twin.domain.models import SimulationResult

    typed = result if isinstance(result, SimulationResult) else None
    if typed is None:
        return
    metrics = typed.metrics
    print("Modeled quantity: urban surface temperature")
    print("Demonstrationsmodell – keine reale stadtklimatische Prognose")  # noqa: RUF001
    print(
        "Surface-temperature summary: "
        f"backend={typed.backend.value} shape={typed.temperatures_c.shape} "
        f"mean={metrics.daily_mean_temperature_c:.3f}°C "
        f"maximum={metrics.daily_max_temperature_c:.3f}°C "
        f"p95={metrics.surface_temperature_p95_c:.3f}°C "
        f"p99={metrics.surface_temperature_p99_c:.3f}°C"
    )
    print(
        "Robust metrics: "
        f"hot_area={metrics.maximum_hot_area_m2:.1f}m² "
        f"path_mean_12_18={metrics.important_path_mean_surface_temperature_12_18_c:.3f}°C "
        f"path_shade_12_18={metrics.important_path_shade_fraction_12_18:.3f}"
    )
    print(
        "Cooling relative to baseline: "
        f"mean={metrics.average_cooling_effect_c:.3f}°C "
        f"p95={metrics.cooling_effect_p95_c:.3f}°C "
        f"maximum_local={metrics.maximum_cooling_effect_c:.3f}°C "
        f"influenced_cells_mean={metrics.mean_cooling_in_influenced_cells_c:.3f}°C "
        f"hot_area_change={metrics.hot_area_change_vs_baseline_m2:+.1f}m²"
    )
    if comparison_directory is not None:
        baseline_path = comparison_directory / "metrics.json"
        if baseline_path.is_file():
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            mean_change = metrics.daily_mean_temperature_c - baseline["daily_mean_temperature_c"]
            maximum_change = metrics.daily_max_temperature_c - baseline["daily_max_temperature_c"]
            p95_change = metrics.surface_temperature_p95_c - baseline["surface_temperature_p95_c"]
            p99_change = metrics.surface_temperature_p99_c - baseline["surface_temperature_p99_c"]
            print(
                "Before/after change: "
                f"mean={mean_change:+.3f}°C maximum={maximum_change:+.3f}°C "
                f"p95={p95_change:+.3f}°C p99={p99_change:+.3f}°C"
            )
    print(
        f"Runtime: compile_ms={typed.compile_duration_ms:.2f} "
        f"execution_ms={typed.execution_duration_ms:.2f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one run, persist all artifacts and return a meaningful exit code."""
    args = build_parser().parse_args(argv)
    try:
        _prepare_output(args.output, args.overwrite)
    except (OSError, ValueError) as error:
        print(f"ERROR OUTPUT: {error}", file=sys.stderr)
        return 2
    run_id = f"simulation-{uuid4().hex[:12]}"
    event_log = args.output / "event_log.jsonl"
    sink = CompositeEventSink([TerminalEventSink(), JsonlEventSink(event_log)])
    started_at = time.perf_counter()
    started = RunEvent(
        run_id=run_id,
        sequence_no=0,
        agent_name="simulation_engine",
        event_type=EventType.SIMULATION_PROGRESS,
        status=EventStatus.STARTED,
        task_summary="Modeled urban surface-temperature simulation started",
        metadata={"backend": args.backend, "seed": args.seed},
    )
    sink.emit(started)
    try:
        scenario = load_scenario(args.scenario)
        trees = load_tree_layout(args.layout) if args.layout else ()
        config = SimulationConfig.model_validate(
            {**scenario.default_config.model_dump(), "backend": args.backend, "seed": args.seed}
        )
        request = SimulationInput(
            scenario=scenario,
            layout_id=args.layout.stem if args.layout else None,
            additional_trees=trees,
            config=config,
            weather=generate_weather(config),
        )
        result = run_simulation(request, _comparison_temperatures(args.compare_to))
        duration_ms = int((time.perf_counter() - started_at) * 1000)
        sink.emit(
            RunEvent(
                run_id=run_id,
                sequence_no=1,
                agent_name="simulation_engine",
                event_type=EventType.RUN_COMPLETED,
                status=EventStatus.SUCCEEDED,
                task_summary="Modeled urban surface-temperature simulation completed",
                duration_ms=duration_ms,
                parent_event_id=started.event_id,
                metadata={"backend": args.backend, "seed": args.seed},
            )
        )
        save_result(args.output, run_id, request, result)
    except (OSError, ValueError, ValidationError, RuntimeError) as error:
        sink.emit(
            RunEvent(
                run_id=run_id,
                sequence_no=1,
                agent_name="simulation_engine",
                event_type=EventType.RUN_FAILED,
                status=EventStatus.FAILED,
                task_summary="Modeled urban surface-temperature simulation failed",
                duration_ms=int((time.perf_counter() - started_at) * 1000),
                parent_event_id=started.event_id,
                error=EventError(code="SIMULATION_FAILED", message=str(error), retryable=False),
                metadata={"backend": args.backend, "seed": args.seed},
            )
        )
        print(f"ERROR SIMULATION_FAILED: {error}", file=sys.stderr)
        return 1
    if args.summary:
        _print_summary(result, args.compare_to)
    print(f"Artifacts: {args.output}")
    return 0
