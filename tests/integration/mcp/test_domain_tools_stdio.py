"""Real MCP STDIO contract coverage for all ten domain tools."""

from __future__ import annotations

from uuid import uuid4

import pytest

from urban_green_digital_twin.mcp.domain_client import (
    EXPECTED_DOMAIN_TOOLS,
    run_domain_roundtrip,
)
from urban_green_digital_twin.mcp.registry import export_path


@pytest.mark.integration
@pytest.mark.asyncio
async def test_all_domain_tools_complete_one_real_stdio_contract_roundtrip() -> None:
    """MCP-P4-001: tool list, schemas, simulation, optimization and export work over STDIO."""
    run_id = f"test-{uuid4().hex[:10]}"
    valid_tree = {
        "tree_id": "valid",
        "position": {"row": 8, "col": 18},
        "species": "SMALL",
    }
    invalid_tree = {
        "tree_id": "invalid",
        "position": {"row": 23, "col": 10},
        "species": "SMALL",
    }
    filename = f"{run_id}.json"
    requests = [
        ("load_scenario", {"scenario_id": "demo-city-square-v1"}),
        ("get_map_state", {"scenario_id": "demo-city-square-v1"}),
        (
            "detect_heat_islands",
            {"scenario_id": "demo-city-square-v1", "backend": "numpy", "threshold_c": 50},
        ),
        (
            "propose_candidate_cells",
            {"scenario_id": "demo-city-square-v1", "backend": "numpy", "candidate_limit": 6},
        ),
        (
            "validate_tree_layout",
            {
                "scenario_id": "demo-city-square-v1",
                "trees": [invalid_tree],
                "tree_count": 1,
                "budget_units": 6_000,
            },
        ),
        (
            "simulate_temperature",
            {
                "scenario_id": "demo-city-square-v1",
                "trees": [valid_tree],
                "backend": "numpy",
            },
        ),
        (
            "evaluate_tree_layout",
            {
                "scenario_id": "demo-city-square-v1",
                "trees": [valid_tree],
                "backend": "numpy",
                "budget_units": 6_000,
            },
        ),
        (
            "compare_scenarios",
            {
                "scenario_id": "demo-city-square-v1",
                "trees": [valid_tree],
                "backend": "numpy",
            },
        ),
        (
            "optimize_tree_layout",
            {
                "scenario_id": "demo-city-square-v1",
                "run_id": run_id,
                "backend": "numpy",
                "tree_count": 1,
                "budget_units": 6_000,
                "max_candidates": 6,
                "max_local_rounds": 0,
            },
        ),
        ("export_results", {"run_id": run_id, "filename": filename}),
    ]
    names, responses = await run_domain_roundtrip(requests, request_timeout_seconds=180)
    assert names == EXPECTED_DOMAIN_TOOLS
    assert all(response.ok for response in responses)
    assert responses[4].data["valid"] is False
    assert responses[5].data["metrics"]["modeled_quantity"] == ("modeled_urban_surface_temperature")
    assert responses[7].data["definition"] == "layout_minus_baseline"
    assert responses[8].data["status"] == "succeeded"
    assert responses[9].data["relative_path"] == f"exports/{filename}"
    assert export_path(filename).is_file()


@pytest.mark.integration
def test_mcp_registry_blocks_path_traversal() -> None:
    """MCP-P4-002: export path confinement rejects traversal before file access."""
    with pytest.raises(ValueError, match="PATH_NOT_ALLOWED"):
        export_path("../escape.json")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_request_timeout_is_explicit_and_cleans_up_stdio_context() -> None:
    """MCP-P4-003: an actual bounded call reports TIMEOUT instead of hanging."""
    with pytest.raises(RuntimeError, match="TIMEOUT"):
        await run_domain_roundtrip(
            [("load_scenario", {"scenario_id": "demo-city-square-v1"})],
            startup_timeout_seconds=15,
            request_timeout_seconds=1e-9,
        )
