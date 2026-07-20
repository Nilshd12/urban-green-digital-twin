"""Integration test for the real local MCP STDIO process roundtrip."""

from __future__ import annotations

import os

import pytest

from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.mcp.health_client import run_health_roundtrip


@pytest.mark.integration
@pytest.mark.asyncio
async def test_health_check_roundtrip_uses_separate_stdio_process() -> None:
    settings = Settings(
        _env_file=None,
        mcp_startup_timeout_seconds=15,
        mcp_request_timeout_seconds=10,
    )

    response = await run_health_roundtrip(settings)

    assert response.status == "ok"
    assert response.server_name == "urban-green-health"
    assert response.protocol == "stdio"
    assert response.process_id != os.getpid()
    assert response.timestamp.tzinfo is not None
