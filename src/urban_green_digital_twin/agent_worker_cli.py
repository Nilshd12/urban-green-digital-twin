"""Dedicated worker entry point for agent workflows outside Streamlit's thread."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from urban_green_digital_twin.agent_cli import build_parser, normalized_request_from_args
from urban_green_digital_twin.agents.models import AgentProvider, AgentRunState
from urban_green_digital_twin.agents.session import (
    run_agent_workflow,
    write_json_atomic,
    write_status,
)
from urban_green_digital_twin.agents.worker.cancellation import cancellation_path
from urban_green_digital_twin.agents.worker.heartbeat import heartbeat_loop
from urban_green_digital_twin.config import AppMode, Settings


def worker_parser() -> argparse.ArgumentParser:
    parser = build_parser("urban-green-agent-worker")
    parser.add_argument("--run-id")
    return parser


async def _run(args: argparse.Namespace) -> int:
    project_root = Path(__file__).resolve().parents[2]
    output = (
        (project_root / args.output).resolve()
        if not args.output.is_absolute()
        else args.output.resolve()
    )
    run_root = (project_root / "runs").resolve()
    if run_root not in output.parents:
        print("ERROR PATH_NOT_ALLOWED: worker output must be below runs", file=sys.stderr)
        return 2
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        print("ERROR OUTPUT_EXISTS: use --overwrite", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    resolved_run_id = args.run_id or f"agent-worker-{uuid4().hex[:12]}"
    write_json_atomic(output / "worker.pid", {"pid": os.getpid(), "run_id": resolved_run_id})
    try:
        settings = Settings(
            app_mode=AppMode(args.mode),
            agent_max_llm_calls=args.max_llm_calls,
            agent_max_revisions=args.max_revisions,
        )
        request = normalized_request_from_args(args)
    except (ValueError, ValidationError) as error:
        print(f"ERROR WORKER_CONFIGURATION: {error}", file=sys.stderr)
        return 2
    provider = AgentProvider.LIVE_GEMINI if args.mode == "live" else AgentProvider.SCRIPTED_DEMO
    write_status(
        output,
        resolved_run_id,
        provider,
        AgentRunState.PENDING,
        "pending",
        "Worker angelegt",
    )
    heartbeat = asyncio.create_task(
        heartbeat_loop(output, resolved_run_id, settings.agent_heartbeat_seconds)
    )
    try:
        await run_agent_workflow(
            request,
            settings=settings,
            output=output,
            run_id=resolved_run_id,
            terminal_events=args.events == "verbose",
            cancellation_file=cancellation_path(output),
        )
    except Exception as error:
        print(f"ERROR WORKER_FAILED: {error}", file=sys.stderr)
        return 1
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run(worker_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
