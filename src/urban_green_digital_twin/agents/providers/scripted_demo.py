"""Offline deterministic role decisions for the explicitly labelled fallback demo."""

from __future__ import annotations

import json
from pathlib import Path

from urban_green_digital_twin.agents.models import PlannerProposal, ProposedTree


class ScriptedDecisionProvider:
    """Load only planner choices; audit and metrics always come from real tools."""

    provider_name = "scripted_demo"

    def __init__(self, fixture_path: Path = Path("data/demo/agent_aha_case.json")) -> None:
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        if payload.get("synthetic") is not True:
            raise ValueError("demo fixture must be explicitly synthetic")
        self._fixture = payload

    def proposal(self, *, guided: bool, corrected: bool = False) -> PlannerProposal:
        """Return a schema-validated choice without supplying audit or metric results."""
        key = "corrected_proposal" if corrected or not guided else "initial_proposal"
        source = self._fixture[key]
        trees = tuple(ProposedTree.model_validate(item) for item in source["trees"])
        return PlannerProposal(
            proposal_id="agent-free-v1" if not guided and not corrected else source["proposal_id"],
            revision=0 if not guided and not corrected else source["revision"],
            scenario_id=self._fixture["scenario_id"],
            positions=tuple(tree.position for tree in trees),
            tree_species=tuple(tree.species for tree in trees),
            trees=trees,
            expected_total_cost=sum(tree.expected_cost_units for tree in trees),
            evidence_summary=(
                "Absichtlich fehlerhafter Vorentwurf für die unabhängige Audit-Demonstration."
                if key == "initial_proposal"
                else (
                    "Deterministische freie Demoauswahl aus erlaubter Kandidatenevidenz."
                    if not guided and not corrected
                    else "Nur die vom echten Audit beanstandeten Positionen wurden ersetzt."
                )
            ),
            source_candidate_ids=tuple(
                tree.source_candidate_id for tree in trees if tree.source_candidate_id is not None
            ),
            assumptions=("Synthetische Demoentscheidung; keine reale Planung.",),
        )

    @property
    def fixture_id(self) -> str:
        return str(self._fixture["fixture_id"])
