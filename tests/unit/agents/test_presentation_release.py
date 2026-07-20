"""Offline release-gate coverage for the complete guided presentation path."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import get_origin

import pytest
from google.adk.agents import LlmAgent

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_contracts = importlib.import_module("adk_apps.urban_green_live.contracts")
_workflow = importlib.import_module("adk_apps.urban_green_live.workflow")
_support = importlib.import_module("scripts.presentation_release_support")
TRACE_STEPS = _contracts.TRACE_STEPS
AdkWebSettings = _contracts.AdkWebSettings
DeterministicCoordinatorFinalAgent = _workflow.DeterministicCoordinatorFinalAgent
build_root_agent = _workflow.build_root_agent
BRANCH_MATRIX = _support.BRANCH_MATRIX
EXPECTED_TRACE_ORDER = _support.EXPECTED_TRACE_ORDER
LEGACY_FINAL_SCHEMA = _support.LEGACY_FINAL_SCHEMA
LLM_SCHEMA_TYPES = _support.LLM_SCHEMA_TYPES
audit_output_schemas = _support.audit_output_schemas
run_presentation_replay = _support.run_presentation_replay


@pytest.mark.unit
def test_release_branch_matrix_declares_all_required_paths() -> None:
    assert [identifier for identifier, _ in BRANCH_MATRIX] == [
        f"{index:02d}" for index in range(1, 15)
    ]


@pytest.mark.unit
def test_release_schema_audit_uses_real_factory_and_safe_transports() -> None:
    entries = audit_output_schemas(PROJECT_ROOT)
    by_name = {entry.schema_name: entry for entry in entries}

    assert set(by_name) == {
        *(schema.__name__ for schema in LLM_SCHEMA_TYPES),
        LEGACY_FINAL_SCHEMA.__name__,
    }
    for schema in LLM_SCHEMA_TYPES:
        entry = by_name[schema.__name__]
        assert entry.transport == "set_model_response"
        assert entry.factory_agents
        assert entry.json_serializable
        assert entry.repair_uses_same_schema
        assert not entry.free_dictionary_paths
        assert not entry.recursive_references
        assert "additional_properties" not in entry.transported_risky_keys
        assert "patternProperties" not in entry.transported_risky_keys
        assert "unevaluatedProperties" not in entry.transported_risky_keys
        assert "propertyNames" not in entry.transported_risky_keys

    legacy = by_name[LEGACY_FINAL_SCHEMA.__name__]
    assert legacy.transport == "unused_legacy_final_schema"
    assert legacy.raw_risky_keys == ("additionalProperties",)
    assert legacy.transported_risky_keys == ()


@pytest.mark.unit
def test_release_root_cause_is_extra_forbid_not_a_final_mapping_field() -> None:
    schema = LEGACY_FINAL_SCHEMA.model_json_schema()

    assert schema["additionalProperties"] is False
    assert LEGACY_FINAL_SCHEMA.model_config["extra"] == "forbid"
    assert all(
        get_origin(field.annotation) not in {dict}
        for field in LEGACY_FINAL_SCHEMA.model_fields.values()
    )
    assert not any(field.annotation is dict for field in LEGACY_FINAL_SCHEMA.model_fields.values())


@pytest.mark.unit
def test_release_factory_has_six_llm_nodes_and_one_deterministic_final_node() -> None:
    root = build_root_agent(
        AdkWebSettings(
            _env_file=None,
            max_llm_calls=12,
            min_llm_interval_seconds=0,
        )
    )
    llm_nodes = [node for node in root.sub_agents if isinstance(node, LlmAgent)]
    final_node = root.sub_agents[-1]

    assert len(llm_nodes) == 6
    assert isinstance(final_node, DeterministicCoordinatorFinalAgent)
    assert final_node.name == "coordinator_final"
    assert [step.agent_name for step in TRACE_STEPS] == list(EXPECTED_TRACE_ORDER)
    assert TRACE_STEPS[-1].transport == "deterministic"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("replay_index", range(1, 21))
async def test_release_guided_presentation_replay_twenty_times(
    tmp_path: Path,
    replay_index: int,
) -> None:
    summary = await run_presentation_replay(
        PROJECT_ROOT,
        tmp_path / f"replay-{replay_index:02d}",
        replay_index=replay_index,
    )

    assert summary.status == "completed"
    assert summary.tree_count == 6
    assert summary.revision_count >= 1
    assert summary.llm_call_count == 6
    assert summary.final_llm_call_count == 0
    assert summary.trace_order == EXPECTED_TRACE_ORDER
