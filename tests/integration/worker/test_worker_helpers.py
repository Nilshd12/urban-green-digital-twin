"""Worker heartbeat, cancellation and safe process-command tests."""

import asyncio
import json
from pathlib import Path

import pytest

from urban_green_digital_twin.agents.worker.cancellation import request_cancellation
from urban_green_digital_twin.agents.worker.heartbeat import heartbeat_loop
from urban_green_digital_twin.agents.worker.process import heartbeat_is_stale, worker_command


@pytest.mark.integration
@pytest.mark.asyncio
async def test_worker_heartbeat_and_cancellation_are_confined(tmp_path: Path) -> None:
    task = asyncio.create_task(heartbeat_loop(tmp_path, "run", 0.01))
    for _ in range(20):
        await asyncio.sleep(0.01)
        if (tmp_path / "heartbeat.json").is_file():
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not heartbeat_is_stale(tmp_path, maximum_age_seconds=2)
    request_cancellation(tmp_path)
    assert (tmp_path / "cancel.requested").read_text(encoding="utf-8") == "cancel\n"
    payload = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == "run"


@pytest.mark.integration
def test_worker_command_is_an_argument_list_without_shell_or_secrets() -> None:
    command = worker_command(["--mode", "demo", "--output", "runs/test"])
    assert command[1:3] == ["-m", "urban_green_digital_twin.agent_worker_cli"]
    assert all("GOOGLE_API_KEY" not in part for part in command)
