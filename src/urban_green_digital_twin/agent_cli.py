"""Command line adapter for controlled live and deterministic agent workflows."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from urban_green_digital_twin.agents.models import NormalizedPlanningRequest, WorkflowVariant
from urban_green_digital_twin.agents.session import run_agent_workflow
from urban_green_digital_twin.config import AppMode, Settings
from urban_green_digital_twin.domain.enums import TreeSpecies
from urban_green_digital_twin.optimization.models import ObjectiveWeights

DEFAULT_REQUEST = (
    "Plane sechs synthetische Baumstandorte zur Reduktion robuster Hitzekennzahlen, "
    "unter Einhaltung aller harten Standort- und Budgetregeln."
)


def build_parser(prog: str = "urban-green-agents") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--mode", choices=["demo", "live"], required=True)
    parser.add_argument("--workflow", choices=["guided", "free"], default="guided")
    parser.add_argument("--scenario-id", default="demo-city-square")
    parser.add_argument("--request", default=DEFAULT_REQUEST)
    parser.add_argument("--tree-count", type=int, default=6)
    parser.add_argument("--budget", type=float, default=30_000)
    parser.add_argument("--weight-mean", type=float, default=0.30)
    parser.add_argument("--weight-p95", type=float, default=0.25)
    parser.add_argument("--weight-hot-area", type=float, default=0.25)
    parser.add_argument("--weight-paths", type=float, default=0.20)
    parser.add_argument(
        "--allowed-species",
        nargs="+",
        choices=[item.value for item in TreeSpecies],
        default=[item.value for item in TreeSpecies],
    )
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument("--max-llm-calls", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--events", choices=["compact", "verbose"], default="compact")
    return parser


def normalized_request_from_args(args: argparse.Namespace) -> NormalizedPlanningRequest:
    return NormalizedPlanningRequest(
        scenario_id=args.scenario_id,
        user_request=args.request,
        tree_count=args.tree_count,
        budget_units=args.budget,
        objective_weights=ObjectiveWeights(
            mean_temperature=args.weight_mean,
            p95_temperature=args.weight_p95,
            hot_area=args.weight_hot_area,
            important_paths=args.weight_paths,
        ),
        allowed_species=tuple(TreeSpecies(item) for item in args.allowed_species),
        workflow=WorkflowVariant(args.workflow),
        max_revisions=args.max_revisions,
    )


def _safe_output(path: Path) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    candidate = (project_root / path).resolve() if not path.is_absolute() else path.resolve()
    run_root = (project_root / "runs").resolve()
    if candidate == run_root or run_root not in candidate.parents:
        raise ValueError("PATH_NOT_ALLOWED: --output must be a child of the project runs directory")
    return candidate


async def execute_args(args: argparse.Namespace) -> int:
    output = _safe_output(args.output)
    if output.exists():
        if not args.overwrite:
            print(
                "ERROR OUTPUT_EXISTS: use --overwrite for an existing run directory",
                file=sys.stderr,
            )
            return 2
        shutil.rmtree(output)
    try:
        settings = Settings(
            app_mode=AppMode(args.mode),
            agent_max_llm_calls=args.max_llm_calls,
            agent_max_revisions=args.max_revisions,
        )
        request = normalized_request_from_args(args)
        result, manifest = await run_agent_workflow(
            request,
            settings=settings,
            output=output,
            run_id=f"agent-{uuid4().hex[:12]}",
            terminal_events=args.events == "verbose",
        )
    except (OSError, RuntimeError, TypeError, ValueError, ValidationError) as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    except Exception as error:  # Framework boundary: ADK exposes several SDK-specific errors.
        print(
            f"ERROR AGENT_WORKFLOW_FAILED: {type(error).__name__}; "
            "see the redacted status and event artifacts.",
            file=sys.stderr,
        )
        return 1
    badge = (
        "LIVE – Gemini/ADK"  # noqa: RUF001 - required German UI typography
        if args.mode == "live"
        else "Fallback-Demomodus – keine Live-LLM-Ausführung"  # noqa: RUF001
    )
    print(f"\n{badge}")
    print(f"Run: {manifest.run_id} · Status: {manifest.status.value}")
    print(
        f"Agentenaufrufe: {manifest.agent_call_count} · LLM: {manifest.llm_call_count} · "
        f"Tools: {manifest.tool_call_count} · Revisionen: {manifest.revision_count}"
    )
    print(f"Final: {result.final_decision.decision_summary}")
    print(f"Artefakte: {args.output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(execute_args(args))


if __name__ == "__main__":
    raise SystemExit(main())
