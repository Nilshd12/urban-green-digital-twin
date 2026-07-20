"""Stable Streamlit session-state keys and reset behavior."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

RESULT_KEY = "urban_green_ui_bundle"
OPTIMIZATION_RESULT_KEY = "urban_green_optimization_bundle"
AGENT_PROCESS_KEY = "urban_green_agent_process"
AGENT_OUTPUT_KEY = "urban_green_agent_output"


def reset_results(state: MutableMapping[str, Any]) -> None:
    """Remove only result state; widget configuration remains explicit."""
    state.pop(RESULT_KEY, None)


def reset_optimization(state: MutableMapping[str, Any]) -> None:
    """Remove only deterministic optimization result state."""
    state.pop(OPTIMIZATION_RESULT_KEY, None)


def reset_agent_run(state: MutableMapping[str, Any]) -> None:
    """Forget UI references without deleting auditable run artifacts."""
    state.pop(AGENT_PROCESS_KEY, None)
    state.pop(AGENT_OUTPUT_KEY, None)
