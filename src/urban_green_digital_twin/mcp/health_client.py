"""Official MCP client roundtrip for the local STDIO health server."""

from __future__ import annotations

import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.mcp.health_server import HealthCheckResponse

_SENSITIVE_ENV_PARTS = ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")


def _safe_child_environment() -> dict[str, str]:
    """Copy the process environment without forwarding credentials to the health server."""
    safe: dict[str, str] = {}
    for key, value in os.environ.items():
        upper_key = key.upper()
        if not any(part in upper_key for part in _SENSITIVE_ENV_PARTS):
            safe[key] = value
    safe["PYTHONUNBUFFERED"] = "1"
    return safe


async def _roundtrip(settings: Settings) -> HealthCheckResponse:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "urban_green_digital_twin.mcp.health_server"],
        env=_safe_child_environment(),
    )
    async with (
        stdio_client(parameters) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await asyncio.wait_for(
            session.initialize(),
            timeout=settings.mcp_startup_timeout_seconds,
        )
        result = await asyncio.wait_for(
            session.call_tool("health_check"),
            timeout=settings.mcp_request_timeout_seconds,
        )

    if result.isError:
        raise RuntimeError("MCP health_check returned an error result")
    if result.structuredContent is None:
        raise RuntimeError("MCP health_check did not return structured content")
    response = HealthCheckResponse.model_validate(result.structuredContent)
    if response.process_id == os.getpid():
        raise RuntimeError("MCP health server did not run in a separate process")
    return response


async def run_health_roundtrip(settings: Settings) -> HealthCheckResponse:
    """Run a timeout-bounded STDIO request and guarantee context-managed cleanup."""
    total_timeout = (
        settings.mcp_startup_timeout_seconds + settings.mcp_request_timeout_seconds + 5.0
    )
    return await asyncio.wait_for(_roundtrip(settings), timeout=total_timeout)
