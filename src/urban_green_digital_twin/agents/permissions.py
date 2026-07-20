"""Technical least-privilege toolsets for the four agent roles and workflow."""

from __future__ import annotations

import os
import sys
from enum import StrEnum
from pathlib import Path

from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters


class AgentRole(StrEnum):
    COORDINATOR = "coordinator"
    URBAN_PLANNER = "urban_planner"
    AUDITOR = "auditor"
    CLIMATE_ANALYST = "climate_analyst"
    TECHNICAL_WORKFLOW = "technical_workflow"


ROLE_TOOLS: dict[AgentRole, frozenset[str]] = {
    AgentRole.COORDINATOR: frozenset({"load_scenario", "compare_scenarios", "export_results"}),
    AgentRole.URBAN_PLANNER: frozenset(
        {"load_scenario", "get_map_state", "detect_heat_islands", "propose_candidate_cells"}
    ),
    AgentRole.AUDITOR: frozenset({"get_map_state", "validate_tree_layout"}),
    AgentRole.CLIMATE_ANALYST: frozenset(
        {"simulate_temperature", "evaluate_tree_layout", "compare_scenarios"}
    ),
    AgentRole.TECHNICAL_WORKFLOW: frozenset({"optimize_tree_layout"}),
}

_SENSITIVE_ENV_PARTS = ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")


class UnauthorizedToolError(PermissionError):
    """Raised before MCP invocation when a role requests an unavailable tool."""


def tools_for_role(role: AgentRole) -> tuple[str, ...]:
    """Return the stable allowlist actually exposed to one role."""
    return tuple(sorted(ROLE_TOOLS[role]))


def authorize_tool(role: AgentRole, tool_name: str) -> None:
    """Enforce least privilege independently of model instructions."""
    if tool_name not in ROLE_TOOLS[role]:
        raise UnauthorizedToolError(f"UNAUTHORIZED_TOOL: {role.value} may not call {tool_name}")


def _safe_mcp_environment() -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not any(part in key.upper() for part in _SENSITIVE_ENV_PARTS)
    }
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def create_adk_mcp_toolset(
    role: AgentRole,
    *,
    timeout_seconds: float,
    project_root: Path,
) -> McpToolset:
    """Build a real STDIO MCP toolset filtered to precisely one role's allowlist."""
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "urban_green_digital_twin.mcp.server"],
        env=_safe_mcp_environment(),
        cwd=project_root,
    )
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=server,
            timeout=timeout_seconds,
        ),
        tool_filter=list(tools_for_role(role)),
    )
