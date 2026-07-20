"""Small deterministic helpers for greedy layout construction."""

from __future__ import annotations

from collections.abc import Iterable

from urban_green_digital_twin.optimization.models import LayoutEvaluation


def best_evaluation(evaluations: Iterable[LayoutEvaluation]) -> LayoutEvaluation | None:
    """Return the best valid evaluation with a canonical hash tie-break."""
    valid = [item for item in evaluations if item.valid and item.objective is not None]
    if not valid:
        return None
    return max(valid, key=lambda item: (item.objective.total_score, item.layout_hash))
