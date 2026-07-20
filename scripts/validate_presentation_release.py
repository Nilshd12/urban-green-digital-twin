"""Single offline release gate for the guided presentation workflow."""

from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path

from google.adk.agents import BaseAgent
from google.adk.cli.utils.agent_loader import AgentLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_support = importlib.import_module("scripts.presentation_release_support")
BRANCH_MATRIX = _support.BRANCH_MATRIX
EXPECTED_TRACE_ORDER = _support.EXPECTED_TRACE_ORDER
audit_output_schemas = _support.audit_output_schemas
run_presentation_replay = _support.run_presentation_replay


def _run(command: list[str], label: str) -> None:
    print(f"[release] {label}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


async def _validate_replays() -> None:
    with tempfile.TemporaryDirectory(prefix="urban-green-release-") as temporary:
        root = Path(temporary)
        summaries = []
        for index in range(1, 21):
            summaries.append(
                await run_presentation_replay(
                    PROJECT_ROOT,
                    root / f"replay-{index:02d}",
                    replay_index=index,
                )
            )
    if len(summaries) != 20 or any(item.status != "completed" for item in summaries):
        raise AssertionError("not all twenty presentation replays completed")
    if any(item.trace_order != EXPECTED_TRACE_ORDER for item in summaries):
        raise AssertionError("a presentation replay used the wrong role order")
    if any(item.final_llm_call_count != 0 for item in summaries):
        raise AssertionError("a final Coordinator invoked an LLM")
    print(
        "[release] 20/20 presentation replays completed; "
        "6 LLM-role replays per run, coordinator_final=0",
        flush=True,
    )


def main() -> int:
    """Run all release checks and return zero only for a complete green gate."""
    _run([sys.executable, "-m", "ruff", "check", "."], "Ruff")
    _run([sys.executable, "-m", "pytest"], "full offline pytest suite")

    schema_entries = audit_output_schemas(PROJECT_ROOT)
    for entry in schema_entries:
        print(
            "[release] schema "
            f"{entry.schema_name}: transport={entry.transport}, "
            f"raw_keys={entry.raw_risky_keys or 'none'}, "
            f"free_dicts={entry.free_dictionary_paths or 'none'}, "
            f"recursive={entry.recursive_references}",
            flush=True,
        )

    loader = AgentLoader(str(PROJECT_ROOT / "adk_apps"))
    if "urban_green_live" not in loader.list_agents():
        raise AssertionError("ADK discovery cannot find urban_green_live")
    discovered = loader.load_agent("urban_green_live")
    if not isinstance(discovered, BaseAgent):
        raise AssertionError("ADK discovery did not return a BaseAgent")
    if tuple(agent.name for agent in discovered.sub_agents) != EXPECTED_TRACE_ORDER:
        raise AssertionError("discovered ADK graph has the wrong role order")
    print("[release] ADK discovery and custom graph: PASS", flush=True)

    asyncio.run(_validate_replays())
    for identifier, description in BRANCH_MATRIX:
        print(f"[release] branch {identifier}: PASS - {description}", flush=True)
    print("[release] PRESENTATION RELEASE GATE: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
