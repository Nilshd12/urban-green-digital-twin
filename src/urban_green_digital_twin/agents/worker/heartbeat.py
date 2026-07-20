"""Atomic worker heartbeat lifecycle."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

from urban_green_digital_twin.agents.session import write_json_atomic


async def heartbeat_loop(output: Path, run_id: str, interval_seconds: float) -> None:
    """Update a small timestamp file until the owning task is cancelled."""
    while True:
        write_json_atomic(
            output / "heartbeat.json",
            {"run_id": run_id, "timestamp": datetime.now(UTC).isoformat(), "status": "alive"},
        )
        await asyncio.sleep(interval_seconds)
