"""Acceptance rule for deterministic one-tree layout swaps."""

from __future__ import annotations

from urban_green_digital_twin.optimization.models import LayoutEvaluation


def improves(
    candidate: LayoutEvaluation,
    current: LayoutEvaluation,
    minimum_improvement: float,
) -> bool:
    """Accept only a valid, strictly better simulated layout."""
    if not candidate.valid or candidate.objective is None or current.objective is None:
        return False
    return candidate.objective.total_score > current.objective.total_score + minimum_improvement
