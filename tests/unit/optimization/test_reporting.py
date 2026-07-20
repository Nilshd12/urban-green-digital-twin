"""Compact optimization terminal projection tests."""

import io

import pytest

from urban_green_digital_twin.events import EventStatus, EventType, RunEvent
from urban_green_digital_twin.optimization.reporting import CompactOptimizationTerminalSink


@pytest.mark.unit
def test_compact_trace_aggregates_rounds_and_hides_individual_evaluations() -> None:
    stream = io.StringIO()
    sink = CompactOptimizationTerminalSink(stream)
    sink.emit(
        RunEvent(
            run_id="test",
            agent_name="deterministic_optimizer",
            event_type=EventType.CANDIDATE_EVALUATED,
            status=EventStatus.SUCCEEDED,
            task_summary="individual",
        )
    )
    sink.emit(
        RunEvent(
            run_id="test",
            agent_name="deterministic_optimizer",
            event_type=EventType.GREEDY_ROUND_COMPLETED,
            status=EventStatus.SUCCEEDED,
            task_summary="round complete",
            metadata={
                "round": 2,
                "evaluated_layouts": 12,
                "rejected_candidates": 4,
                "best_score": 0.2,
            },
        )
    )
    output = stream.getvalue()
    assert "individual" not in output
    assert "round=2" in output
    assert "evaluated_layouts=12" in output
    assert "rejected_candidates=4" in output
