"""Canonical layout hashing and in-memory evaluation cache."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from urban_green_digital_twin.domain.models import TreePlacement
from urban_green_digital_twin.optimization.models import LayoutEvaluation


def canonical_layout_hash(layout: Sequence[TreePlacement]) -> str:
    """Hash order-independent tree position/species content without private paths."""
    canonical = sorted(
        (
            tree.position.row,
            tree.position.col,
            tree.species.value,
        )
        for tree in layout
    )
    encoded = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LayoutEvaluationCache:
    """Run-local cache preventing duplicate simulations of identical layouts."""

    def __init__(self) -> None:
        self._values: dict[str, LayoutEvaluation] = {}
        self.hits = 0

    def get(self, layout_hash: str) -> LayoutEvaluation | None:
        value = self._values.get(layout_hash)
        if value is None:
            return None
        self.hits += 1
        return value.model_copy(update={"from_cache": True})

    def put(self, evaluation: LayoutEvaluation) -> None:
        self._values[evaluation.layout_hash] = evaluation.model_copy(update={"from_cache": False})

    @property
    def size(self) -> int:
        return len(self._values)
