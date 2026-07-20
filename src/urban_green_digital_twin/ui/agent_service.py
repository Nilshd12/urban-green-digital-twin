"""UI adapter for starting and polling the dedicated local agent worker."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from urban_green_digital_twin.agents.worker import start_worker_process
from urban_green_digital_twin.events import RunEvent
from urban_green_digital_twin.ui.components.agent_controls import AgentControlValues


def start_agent_worker(values: AgentControlValues, run_directory: Path):
    """Start a worker using only validated fixed-name CLI arguments."""
    relative = Path("runs/ui-agents") / f"ui-agent-{uuid4().hex[:12]}"
    output = (
        Path(run_directory).parent / relative if Path(run_directory).is_absolute() else relative
    )
    arguments = [
        "--mode",
        values.mode,
        "--workflow",
        values.workflow,
        "--scenario-id",
        "demo-city-square",
        "--request",
        values.request,
        "--tree-count",
        str(values.tree_count),
        "--budget",
        str(values.budget),
        "--weight-mean",
        str(values.weights[0]),
        "--weight-p95",
        str(values.weights[1]),
        "--weight-hot-area",
        str(values.weights[2]),
        "--weight-paths",
        str(values.weights[3]),
        "--allowed-species",
        *values.allowed_species,
        "--max-revisions",
        str(values.max_revisions),
        "--max-llm-calls",
        "8",
        "--output",
        str(relative).replace("\\", "/"),
        "--events",
        "compact",
    ]
    return start_worker_process(arguments), output.resolve()


def load_agent_events(output: Path) -> tuple[RunEvent, ...]:
    path = output / "event_log.jsonl"
    if not path.is_file():
        return ()
    events: list[RunEvent] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                events.append(RunEvent.model_validate_json(line))
            except ValueError:
                continue
    return tuple(events)


def load_agent_status(output: Path) -> dict[str, object]:
    path = output / "status.json"
    if not path.is_file():
        return {"status": "starting", "workflow_phase": "worker_start"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "status": "failed",
            "workflow_phase": "status_read",
            "message": "Statusdatei ungültig",
        }
