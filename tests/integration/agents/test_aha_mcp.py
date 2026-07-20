"""Real MCP audit of the reproducible guided Aha fixture."""

from pathlib import Path

import pytest

from urban_green_digital_twin.agents.providers.scripted_demo import ScriptedDecisionProvider
from urban_green_digital_twin.mcp.domain_client import run_domain_roundtrip


@pytest.mark.integration
@pytest.mark.asyncio
async def test_guided_first_proposal_has_real_utility_and_path_violations() -> None:
    provider = ScriptedDecisionProvider(Path("data/demo/agent_aha_case.json"))
    first = provider.proposal(guided=True)
    second = provider.proposal(guided=True, corrected=True)

    def request(proposal):
        return {
            "scenario_id": "demo-city-square-v1",
            "trees": [item.to_placement().model_dump(mode="json") for item in proposal.trees],
            "budget_units": 30000,
            "tree_count": 6,
        }

    _, responses = await run_domain_roundtrip(
        [
            ("validate_tree_layout", request(first)),
            ("validate_tree_layout", request(second)),
        ],
        request_timeout_seconds=30,
    )
    assert responses[0].data is not None
    assert responses[1].data is not None
    first_codes = {item["code"] for item in responses[0].data["violations"]}
    assert {"UTILITY_PROTECTION_OCCUPIED", "IMPORTANT_PATH_OCCUPIED"} <= first_codes
    assert responses[1].data["valid"] is True
