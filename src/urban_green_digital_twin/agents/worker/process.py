"""Safe process-list construction and UI-side worker monitoring."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def worker_command(arguments: list[str]) -> list[str]:
    """Build a secret-free Python module command; shell execution is never used."""
    return [sys.executable, "-m", "urban_green_digital_twin.agent_worker_cli", *arguments]


def start_worker_process(arguments: list[str]) -> subprocess.Popen[bytes]:
    """Start exactly one owned worker in a separate local process group."""
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(worker_command(arguments), creationflags=creationflags)


def request_worker_cancellation(output: Path) -> None:
    """Write the confined cancellation marker consumed by the workflow."""
    from urban_green_digital_twin.agents.worker.cancellation import request_cancellation

    request_cancellation(output)


def heartbeat_is_stale(output: Path, *, maximum_age_seconds: float = 5.0) -> bool:
    """Return true for missing, invalid or older-than-threshold heartbeat data."""
    path = output / "heartbeat.json"
    if not path.is_file():
        return True
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        timestamp = datetime.fromisoformat(payload["timestamp"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return True
    if timestamp.tzinfo is None:
        return True
    return (datetime.now(UTC) - timestamp.astimezone(UTC)).total_seconds() > maximum_age_seconds
