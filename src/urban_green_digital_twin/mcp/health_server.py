"""Minimal local MCP STDIO health server used only for compatibility diagnostics."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict

SERVER_NAME = "urban-green-health"


class HealthCheckResponse(BaseModel):
    """Structured response returned by the health tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"]
    server_name: Literal["urban-green-health"]
    protocol: Literal["stdio"]
    process_id: int
    timestamp: datetime


mcp = FastMCP(SERVER_NAME, log_level="ERROR")


@mcp.tool()
def health_check() -> HealthCheckResponse:
    """Return local process and protocol health without external IO."""
    return HealthCheckResponse(
        status="ok",
        server_name=SERVER_NAME,
        protocol="stdio",
        process_id=os.getpid(),
        timestamp=datetime.now(UTC),
    )


def main() -> None:
    """Run the health server exclusively over standard input/output."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
