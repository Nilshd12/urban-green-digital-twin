"""Local domain MCP server using STDIO only."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from urban_green_digital_twin.mcp.tool_handlers import (
    compare_scenarios_handler,
    detect_heat_islands_handler,
    evaluate_tree_layout_handler,
    export_results_handler,
    get_map_state_handler,
    load_scenario_handler,
    optimize_tree_layout_handler,
    propose_candidate_cells_handler,
    simulate_temperature_handler,
    validate_tree_layout_handler,
)
from urban_green_digital_twin.mcp.tool_schemas import (
    CandidateInput,
    EvaluationInput,
    ExportInput,
    HeatIslandInput,
    LayoutInput,
    OptimizeToolInput,
    ScenarioInput,
    SimulationToolInput,
    ToolResponse,
)

mcp = FastMCP("urban-green-domain-tools", log_level="ERROR")


@mcp.tool(description="Load one allowlisted synthetic scenario by ID.")
def load_scenario(request: ScenarioInput) -> ToolResponse:
    return load_scenario_handler(request)


@mcp.tool(description="Return bounded map metadata and layer counts for a scenario ID.")
def get_map_state(request: ScenarioInput) -> ToolResponse:
    return get_map_state_handler(request)


@mcp.tool(description="Detect connected modeled heat islands using a real simulation.")
def detect_heat_islands(request: HeatIslandInput) -> ToolResponse:
    return detect_heat_islands_handler(request)


@mcp.tool(description="Generate deterministic, prechecked and transparently scored plant cells.")
def propose_candidate_cells(request: CandidateInput) -> ToolResponse:
    return propose_candidate_cells_handler(request)


@mcp.tool(description="Validate every hard spatial and budget rule for a tree layout.")
def validate_tree_layout(request: LayoutInput) -> ToolResponse:
    return validate_tree_layout_handler(request)


@mcp.tool(description="Simulate modeled urban surface temperature with an explicit backend.")
def simulate_temperature(request: SimulationToolInput) -> ToolResponse:
    return simulate_temperature_handler(request)


@mcp.tool(description="Validate, simulate and score one tree layout against its baseline.")
def evaluate_tree_layout(request: EvaluationInput) -> ToolResponse:
    return evaluate_tree_layout_handler(request)


@mcp.tool(description="Compare a layout to baseline; differences are layout minus baseline.")
def compare_scenarios(request: SimulationToolInput) -> ToolResponse:
    return compare_scenarios_handler(request)


@mcp.tool(description="Run the deterministic simulation-based tree-layout optimizer.")
def optimize_tree_layout(request: OptimizeToolInput) -> ToolResponse:
    return optimize_tree_layout_handler(request)


@mcp.tool(description="Export a completed MCP optimization run under the confined export root.")
def export_results(request: ExportInput) -> ToolResponse:
    return export_results_handler(request)


def main() -> None:
    """Start the domain server over STDIO without opening a network port."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
