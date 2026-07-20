"""Console adapter for deterministic tree-layout optimization."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from urban_green_digital_twin.domain.enums import SimulationBackend, TreeSpecies
from urban_green_digital_twin.events import (
    CompositeEventSink,
    EventError,
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.optimization.models import ObjectiveWeights, OptimizationConfig
from urban_green_digital_twin.optimization.reporting import (
    CompactOptimizationTerminalSink,
    print_optimization_summary,
)
from urban_green_digital_twin.optimization.result_store import save_optimization_result
from urban_green_digital_twin.optimization.service import OptimizationService
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout


def build_parser() -> argparse.ArgumentParser:
    """Build the portable optimization command parser."""
    parser = argparse.ArgumentParser(
        prog="urban-green-optimize",
        description="Deterministic simulation-based optimization on synthetic data.",
    )
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=[item.value for item in SimulationBackend], default="jax"
    )
    parser.add_argument("--tree-count", type=int, default=6)
    parser.add_argument("--budget", type=float, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-mean", type=float, default=0.30)
    parser.add_argument("--weight-p95", type=float, default=0.25)
    parser.add_argument("--weight-hot-area", type=float, default=0.25)
    parser.add_argument("--weight-paths", type=float, default=0.20)
    parser.add_argument(
        "--allowed-species",
        default="SMALL,MEDIUM,LARGE",
        help="Comma-separated subset of SMALL,MEDIUM,LARGE",
    )
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument("--max-local-rounds", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trace", choices=["compact", "verbose"], default="compact")
    return parser


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists; use --overwrite: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def _species(value: str) -> tuple[TreeSpecies, ...]:
    entries = tuple(TreeSpecies(item.strip().upper()) for item in value.split(",") if item.strip())
    if not entries:
        raise ValueError("Mindestens eine erlaubte Baumart ist erforderlich")
    return entries


def main(argv: Sequence[str] | None = None) -> int:
    """Run optimization, persist artifacts and return stable non-zero error codes."""
    args = build_parser().parse_args(argv)
    try:
        _prepare_output(args.output, args.overwrite)
    except OSError as error:
        print(f"ERROR OUTPUT: {error}", file=sys.stderr)
        return 2
    run_id = f"optimization-{uuid4().hex[:12]}"
    terminal = TerminalEventSink() if args.trace == "verbose" else CompactOptimizationTerminalSink()
    sink = CompositeEventSink([terminal, JsonlEventSink(args.output / "event_log.jsonl")])
    try:
        weights = ObjectiveWeights(
            mean_temperature=args.weight_mean,
            p95_temperature=args.weight_p95,
            hot_area=args.weight_hot_area,
            important_paths=args.weight_paths,
        )
        config = OptimizationConfig(
            tree_count=args.tree_count,
            budget_units=args.budget,
            seed=args.seed,
            backend=args.backend,
            weights=weights,
            allowed_species=_species(args.allowed_species),
            max_candidates=args.max_candidates,
            max_local_rounds=args.max_local_rounds,
        )
        scenario = load_scenario(args.scenario)
        example = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
        run = OptimizationService().optimize(
            scenario,
            example,
            config,
            run_id=run_id,
            event_sink=sink,
        )
        save_optimization_result(args.output, run.result)
    except (OSError, ValueError, RuntimeError, ValidationError) as error:
        failure = RunEvent(
            run_id=run_id,
            sequence_no=0,
            agent_name="deterministic_optimizer",
            event_type=EventType.OPTIMIZATION_FAILED,
            status=EventStatus.FAILED,
            task_summary="Deterministische Optimierung fehlgeschlagen",
            error=EventError(code="OPTIMIZATION_FAILED", message=str(error), retryable=False),
        )
        sink.emit(failure)
        print(f"ERROR OPTIMIZATION_FAILED: {error}", file=sys.stderr)
        return 1
    print_optimization_summary(run.result)
    if args.trace == "verbose":
        for iteration in run.result.trace.iterations:
            print(iteration.model_dump_json())
    print(f"Artifacts: {args.output}")
    return 0
