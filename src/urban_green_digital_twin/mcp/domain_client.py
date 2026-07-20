"""Timeout-bounded client for real local domain-tool MCP STDIO roundtrips."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Sequence

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from urban_green_digital_twin.mcp.tool_schemas import ToolResponse

EXPECTED_DOMAIN_TOOLS = {
    "load_scenario",
    "get_map_state",
    "detect_heat_islands",
    "propose_candidate_cells",
    "validate_tree_layout",
    "simulate_temperature",
    "evaluate_tree_layout",
    "compare_scenarios",
    "optimize_tree_layout",
    "export_results",
}
_SENSITIVE_ENV_PARTS = ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")
OPTIMIZER_TOOL_NAME = "optimize_tree_layout"


class McpToolTimeoutError(RuntimeError):
    """Safe, structured timeout for one known local MCP tool call."""

    def __init__(
        self,
        *,
        tool_name: str,
        configured_timeout_seconds: float,
        elapsed_seconds: float,
        workflow_phase: str | None = None,
        role: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.configured_timeout_seconds = configured_timeout_seconds
        self.elapsed_seconds = elapsed_seconds
        self.workflow_phase = workflow_phase
        self.role = role
        super().__init__(
            "MCP_TOOL_TIMEOUT: Die lokale Optimierung hat das konfigurierte "
            "Zeitlimit überschritten."
        )

    def with_workflow_context(self, *, workflow_phase: str, role: str) -> McpToolTimeoutError:
        """Copy the safe transport error with application-owned workflow context."""
        return McpToolTimeoutError(
            tool_name=self.tool_name,
            configured_timeout_seconds=self.configured_timeout_seconds,
            elapsed_seconds=self.elapsed_seconds,
            workflow_phase=workflow_phase,
            role=role,
        )


def _contains_timeout(error: BaseException) -> bool:
    if isinstance(error, TimeoutError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return any(_contains_timeout(item) for item in error.exceptions)
    return False


def find_mcp_tool_timeout(error: BaseException) -> McpToolTimeoutError | None:
    """Find a tool timeout through ADK/async exception wrapping without leaking details."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, McpToolTimeoutError):
            return current
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


def mcp_timeout_for_tool(
    tool_name: str,
    *,
    request_timeout_seconds: float,
    optimizer_timeout_seconds: float,
) -> float:
    """Resolve the one intentionally long-running tool without widening other calls."""
    return (
        optimizer_timeout_seconds if tool_name == OPTIMIZER_TOOL_NAME else request_timeout_seconds
    )


def _timeout_error() -> RuntimeError:
    return RuntimeError(
        "TIMEOUT: MCP-STDIO-Anfrage überschritt das konfigurierte Zeitlimit; "
        "der lokale Serverprozess wurde beendet."
    )


def _safe_environment() -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not any(part in key.upper() for part in _SENSITIVE_ENV_PARTS)
    }
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


async def run_domain_roundtrip(
    requests: Sequence[tuple[str, dict[str, object]]],
    *,
    startup_timeout_seconds: float = 15.0,
    request_timeout_seconds: float = 120.0,
    optimizer_timeout_seconds: float = 60.0,
) -> tuple[set[str], tuple[ToolResponse, ...]]:
    """Start one owned server process, list tools, call requests and cleanly close it."""
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "urban_green_digital_twin.mcp.server"],
        env=_safe_environment(),
    )
    responses: list[ToolResponse] = []
    try:
        async with (
            stdio_client(parameters) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await asyncio.wait_for(session.initialize(), timeout=startup_timeout_seconds)
            listing = await asyncio.wait_for(session.list_tools(), timeout=request_timeout_seconds)
            names = {tool.name for tool in listing.tools}
            for name, request in requests:
                timeout_seconds = mcp_timeout_for_tool(
                    name,
                    request_timeout_seconds=request_timeout_seconds,
                    optimizer_timeout_seconds=optimizer_timeout_seconds,
                )
                started = time.perf_counter()
                try:
                    result = await asyncio.wait_for(
                        session.call_tool(name, {"request": request}),
                        timeout=timeout_seconds,
                    )
                except TimeoutError as error:
                    if name != OPTIMIZER_TOOL_NAME:
                        raise _timeout_error() from error
                    raise McpToolTimeoutError(
                        tool_name=name,
                        configured_timeout_seconds=timeout_seconds,
                        elapsed_seconds=time.perf_counter() - started,
                    ) from error
                if result.structuredContent is None:
                    raise RuntimeError(f"MCP tool {name} returned no structured content")
                responses.append(ToolResponse.model_validate(result.structuredContent))
    except McpToolTimeoutError:
        raise
    except TimeoutError as error:
        raise _timeout_error() from error
    except BaseExceptionGroup as error:
        tool_timeout = find_mcp_tool_timeout(error)
        if tool_timeout is not None:
            raise tool_timeout from error
        if _contains_timeout(error):
            raise _timeout_error() from error
        raise
    return names, tuple(responses)
