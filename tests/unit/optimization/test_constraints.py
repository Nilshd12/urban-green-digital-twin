"""CON-001..008: individually testable hard layout constraints."""

from pathlib import Path

import pytest

from urban_green_digital_twin.domain import GridPosition, TreePlacement, TreeSpecies
from urban_green_digital_twin.optimization.constraints import validate_tree_layout
from urban_green_digital_twin.optimization.models import ConstraintCode, OptimizationConfig
from urban_green_digital_twin.scenarios import load_tree_layout


def _tree(tree_id: str, row: int, col: int, species: TreeSpecies = TreeSpecies.SMALL):
    return TreePlacement(
        tree_id=tree_id,
        position=GridPosition(row=row, col=col),
        species=species,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tree", "code"),
    [
        (_tree("outside", 99, 99), ConstraintCode.OUT_OF_BOUNDS),
        (_tree("building", 4, 4), ConstraintCode.BUILDING_OCCUPIED),
        (_tree("normal-path", 3, 24), ConstraintCode.NORMAL_PATH_OCCUPIED),
        (_tree("important-path", 23, 10), ConstraintCode.IMPORTANT_PATH_OCCUPIED),
        (_tree("utility", 14, 30), ConstraintCode.UTILITY_PROTECTION_OCCUPIED),
        (_tree("restricted", 17, 17), ConstraintCode.RESTRICTED_ZONE_OCCUPIED),
    ],
)
def test_con_001_to_005_blocked_cells_are_rejected(demo_scenario, tree, code) -> None:
    report = validate_tree_layout(demo_scenario, (tree,), OptimizationConfig())
    assert not report.valid
    assert code in {item.code for item in report.violations}
    assert all(item.description_de and item.correction_de for item in report.violations)


@pytest.mark.unit
def test_con_006_tree_distances_duplicate_and_canopy_are_rejected(demo_scenario) -> None:
    layout = (
        _tree("near-existing", 14, 6),
        _tree("near-new", 14, 8),
        _tree("duplicate", 14, 8),
        _tree("large-near-building", 14, 42, TreeSpecies.LARGE),
    )
    report = validate_tree_layout(demo_scenario, layout, OptimizationConfig())
    codes = {item.code for item in report.violations}
    assert ConstraintCode.EXISTING_TREE_CLEARANCE in codes
    assert ConstraintCode.NEW_TREE_CLEARANCE in codes
    assert ConstraintCode.DUPLICATE_TREE_CELL in codes
    assert ConstraintCode.CANOPY_BUILDING_CLEARANCE in codes


@pytest.mark.unit
def test_con_007_budget_boundary_and_valid_layout(demo_scenario) -> None:
    layout = load_tree_layout(Path("data/layouts/example_tree_layout.json"))
    exact = OptimizationConfig(budget_units=26_500)
    assert validate_tree_layout(demo_scenario, layout, exact).valid
    over = exact.model_copy(update={"budget_units": 26_499})
    report = validate_tree_layout(demo_scenario, layout, over)
    assert ConstraintCode.BUDGET_EXCEEDED in {item.code for item in report.violations}


@pytest.mark.unit
def test_con_008_report_order_and_fingerprint_are_reproducible(demo_scenario) -> None:
    layout = (_tree("b", 23, 30), _tree("a", 23, 30))
    first = validate_tree_layout(demo_scenario, layout, OptimizationConfig())
    second = validate_tree_layout(demo_scenario, layout, OptimizationConfig())
    assert first == second
    assert [item.code.value for item in first.violations] == sorted(
        item.code.value for item in first.violations
    )
