"""Candidate, objective and canonical cache tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.domain import (
    GridPosition,
    SimulationBackend,
    SimulationConfig,
    SimulationInput,
    TreePlacement,
    TreeSpecies,
)
from urban_green_digital_twin.optimization.cache import LayoutEvaluationCache, canonical_layout_hash
from urban_green_digital_twin.optimization.candidates import propose_candidate_cells
from urban_green_digital_twin.optimization.constraints import validate_tree_layout
from urban_green_digital_twin.optimization.models import (
    ConstraintCode,
    ConstraintResult,
    ConstraintViolation,
    LayoutEvaluation,
    ObjectiveWeights,
    OptimizationConfig,
)
from urban_green_digital_twin.optimization.objective import calculate_objective
from urban_green_digital_twin.scenarios import load_tree_layout
from urban_green_digital_twin.simulation import run_simulation


@pytest.fixture(scope="module")
def numpy_baseline(baseline_input: SimulationInput):
    config = SimulationConfig.model_validate(
        {**baseline_input.config.model_dump(), "backend": SimulationBackend.NUMPY}
    )
    return run_simulation(baseline_input.model_copy(update={"config": config}))


@pytest.mark.unit
def test_candidates_are_valid_bounded_and_deterministically_ordered(
    demo_scenario, numpy_baseline
) -> None:
    config = OptimizationConfig(max_candidates=15, backend=SimulationBackend.NUMPY)
    first, rejected = propose_candidate_cells(demo_scenario, numpy_baseline, config)
    second, _ = propose_candidate_cells(demo_scenario, numpy_baseline, config)
    assert first == second
    assert len(first) == 15
    assert rejected
    assert all(demo_scenario.plantable_mask[c.position.row][c.position.col] for c in first)
    assert all(c.allowed_species and 0 <= c.score.total <= 1 for c in first)
    assert first[0].score.heat_island_proximity > 0
    assert any(c.score.important_path_proximity > 0.5 for c in first)


@pytest.mark.unit
def test_objective_weights_require_exact_nonnegative_sum() -> None:
    with pytest.raises(ValidationError, match="Summe"):
        ObjectiveWeights(
            mean_temperature=0.4, p95_temperature=0.3, hot_area=0.3, important_paths=0.2
        )
    with pytest.raises(ValidationError):
        ObjectiveWeights(
            mean_temperature=-0.1, p95_temperature=0.4, hot_area=0.4, important_paths=0.3
        )


@pytest.mark.unit
def test_objective_baseline_is_neutral_and_better_metrics_raise_score(
    demo_scenario, numpy_baseline, baseline_input
) -> None:
    config = OptimizationConfig(backend=SimulationBackend.NUMPY)
    neutral = calculate_objective(
        numpy_baseline.metrics, numpy_baseline.metrics, demo_scenario, (), config
    )
    assert neutral.total_score == pytest.approx(0.0)
    trees = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    layout = run_simulation(
        baseline_input.model_copy(
            update={
                "additional_trees": trees,
                "config": baseline_input.config.model_copy(
                    update={"backend": SimulationBackend.NUMPY}
                ),
            }
        ),
        numpy_baseline.temperatures_c,
    )
    improved = calculate_objective(
        numpy_baseline.metrics, layout.metrics, demo_scenario, trees, config
    )
    assert improved.total_score > neutral.total_score
    assert improved.path_temperature_component > 0
    assert improved.path_shade_component > 0
    assert improved.total_soft_penalty == pytest.approx(
        improved.concentration_penalty
        + improved.cost_efficiency_penalty
        + improved.similarity_penalty
    )


@pytest.mark.unit
def test_invalid_layout_is_rejected_before_objective(demo_scenario) -> None:
    trees = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    config = OptimizationConfig(budget_units=20_000)
    assert not validate_tree_layout(demo_scenario, trees, config).valid


@pytest.mark.unit
def test_layout_hash_is_order_independent_and_cache_counts_hits(demo_scenario) -> None:
    trees = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    assert canonical_layout_hash(trees) == canonical_layout_hash(tuple(reversed(trees)))
    assert canonical_layout_hash(trees) != canonical_layout_hash(trees[:-1])
    cache = LayoutEvaluationCache()
    layout_hash = canonical_layout_hash(trees)
    assert cache.get(layout_hash) is None
    assert cache.hits == 0
    violation = ConstraintViolation(
        code=ConstraintCode.NOT_PLANTABLE,
        tree_id="x",
        position=GridPosition(row=0, col=0),
        description_de="Nicht pflanzbar.",
        correction_de="Pflanzfläche wählen.",
    )
    invalid = LayoutEvaluation(
        layout_hash=layout_hash,
        layout=(
            TreePlacement(
                tree_id="x",
                position=GridPosition(row=0, col=0),
                species=TreeSpecies.SMALL,
            ),
        ),
        valid=False,
        constraint_result=ConstraintResult(
            valid=False,
            violations=(violation,),
            total_cost_units=2_500,
            budget_units=30_000,
            constraint_fingerprint="0" * 64,
        ),
    )
    cache.put(invalid)
    assert cache.get(layout_hash).from_cache is True
    assert cache.hits == 1
