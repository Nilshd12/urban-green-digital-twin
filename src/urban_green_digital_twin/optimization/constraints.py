"""Pure deterministic validation of all hard tree-layout constraints."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence

import numpy as np

from urban_green_digital_twin.domain.enums import MaterialType
from urban_green_digital_twin.domain.models import GridPosition, TreePlacement, UrbanScenario
from urban_green_digital_twin.optimization.models import (
    ConstraintCode,
    ConstraintResult,
    ConstraintViolation,
    OptimizationConfig,
)


def _distance_m(left: GridPosition, right: GridPosition, cell_size_m: float) -> float:
    return math.hypot(left.row - right.row, left.col - right.col) * cell_size_m


def _distance_to_mask_m(
    position: GridPosition, mask: Sequence[Sequence[bool]] | np.ndarray, cell_size_m: float
) -> float:
    cells = np.argwhere(np.asarray(mask, dtype=bool))
    if not cells.size:
        return math.inf
    delta = cells - np.asarray([position.row, position.col])
    return float(np.min(np.hypot(delta[:, 0], delta[:, 1])) * cell_size_m)


def layout_cost(layout: Sequence[TreePlacement], config: OptimizationConfig) -> float:
    """Return synthetic demonstration cost; values are explicitly not market prices."""
    return float(sum(config.tree_costs[tree.species] for tree in layout))


def _violation(
    code: ConstraintCode,
    tree: TreePlacement | None,
    description: str,
    correction: str,
    *,
    measured: float | None = None,
    allowed: float | None = None,
    unit: str | None = None,
) -> ConstraintViolation:
    return ConstraintViolation(
        code=code,
        tree_id=tree.tree_id if tree else None,
        position=tree.position if tree else None,
        description_de=description,
        measured_value=measured,
        allowed_limit=allowed,
        unit=unit,
        correction_de=correction,
    )


def validate_tree_layout(
    scenario: UrbanScenario,
    layout: Sequence[TreePlacement],
    config: OptimizationConfig,
) -> ConstraintResult:
    """Evaluate every applicable hard rule and return all deterministic violations."""
    violations: list[ConstraintViolation] = []
    catalog = {item.species: item for item in scenario.tree_species}
    cells: dict[tuple[int, int], TreePlacement] = {}
    for tree in layout:
        row, col = tree.position.row, tree.position.col
        cell = (row, col)
        if cell in cells:
            violations.append(
                _violation(
                    ConstraintCode.DUPLICATE_TREE_CELL,
                    tree,
                    f"Die Stammzelle {cell} wird mehrfach verwendet.",
                    "Für jeden neuen Baum eine eindeutige Rasterzelle wählen.",
                    measured=2,
                    allowed=1,
                    unit="Belegungen",
                )
            )
        else:
            cells[cell] = tree
        if not (0 <= row < scenario.height and 0 <= col < scenario.width):
            violations.append(
                _violation(
                    ConstraintCode.OUT_OF_BOUNDS,
                    tree,
                    f"Die Position ({row}, {col}) liegt außerhalb des Rasters.",
                    f"Zeile 0-{scenario.height - 1} und Spalte 0-{scenario.width - 1} verwenden.",
                )
            )
            continue
        if not scenario.plantable_mask[row][col]:
            violations.append(
                _violation(
                    ConstraintCode.NOT_PLANTABLE,
                    tree,
                    "Die Stammzelle ist nicht als pflanzbar gekennzeichnet.",
                    "Eine grün markierte Pflanzzelle wählen.",
                )
            )
        checks = (
            (
                scenario.material_grid[row][col] is MaterialType.BUILDING,
                ConstraintCode.BUILDING_OCCUPIED,
                "Die Stammzelle liegt auf einem Gebäude.",
                "Standort außerhalb von Gebäuden wählen.",
            ),
            (
                scenario.normal_path_mask[row][col],
                ConstraintCode.NORMAL_PATH_OCCUPIED,
                "Die Stammzelle liegt auf einem normalen Weg.",
                "Weg vollständig freihalten.",
            ),
            (
                scenario.important_path_mask[row][col],
                ConstraintCode.IMPORTANT_PATH_OCCUPIED,
                "Die Stammzelle liegt auf einem wichtigen Fußweg.",
                "Wichtigen Fußweg vollständig freihalten.",
            ),
            (
                scenario.utility_protection_mask[row][col],
                ConstraintCode.UTILITY_PROTECTION_OCCUPIED,
                "Die Stammzelle liegt in einer Leitungsschutzzone.",
                "Standort außerhalb der Leitungsschutzzone wählen.",
            ),
            (
                scenario.restricted_mask[row][col],
                ConstraintCode.RESTRICTED_ZONE_OCCUPIED,
                "Die Stammzelle liegt in einer sonstigen Sperrfläche.",
                "Standort außerhalb der Sperrfläche wählen.",
            ),
        )
        for active, code, description, correction in checks:
            if active:
                violations.append(_violation(code, tree, description, correction))

        properties = catalog.get(tree.species)
        if properties is None:
            violations.append(
                _violation(
                    ConstraintCode.UNKNOWN_TREE_SPECIES,
                    tree,
                    "Die Baumart ist im synthetischen Katalog nicht definiert.",
                    "Eine erlaubte Baumart wählen.",
                )
            )
            continue
        building_distance = _distance_to_mask_m(
            tree.position,
            np.asarray(scenario.building_height_m, dtype=float) > 0,
            scenario.cell_size_m,
        )
        required_building = properties.canopy_radius_m + config.min_building_clearance_m
        if building_distance < required_building:
            violations.append(
                _violation(
                    ConstraintCode.CANOPY_BUILDING_CLEARANCE,
                    tree,
                    "Kronen- und Sicherheitsbereich ragt zu nah an ein Gebäude.",
                    "Standort weiter vom Gebäude entfernen oder kleinere Baumart wählen.",
                    measured=building_distance,
                    allowed=required_building,
                    unit="m Mindestabstand",
                )
            )
        restricted_distance = _distance_to_mask_m(
            tree.position, scenario.restricted_mask, scenario.cell_size_m
        )
        required_restricted = properties.canopy_radius_m + config.min_restricted_clearance_m
        if restricted_distance < required_restricted:
            violations.append(
                _violation(
                    ConstraintCode.CANOPY_RESTRICTED_CLEARANCE,
                    tree,
                    "Kronen- und Sicherheitsbereich ragt zu nah an eine Sperrfläche.",
                    "Standort weiter von der Sperrfläche entfernen oder kleinere Baumart wählen.",
                    measured=restricted_distance,
                    allowed=required_restricted,
                    unit="m Mindestabstand",
                )
            )
        for mask, minimum, code, label in (
            (
                scenario.utility_protection_mask,
                config.min_utility_clearance_m,
                ConstraintCode.UTILITY_CLEARANCE,
                "Leitungsschutzzone",
            ),
            (
                scenario.important_path_mask,
                config.min_important_path_clearance_m,
                ConstraintCode.IMPORTANT_PATH_CLEARANCE,
                "wichtigen Fußweg",
            ),
        ):
            distance = _distance_to_mask_m(tree.position, mask, scenario.cell_size_m)
            if distance < minimum:
                violations.append(
                    _violation(
                        code,
                        tree,
                        f"Der Stammabstand zum {label} ist zu klein.",
                        f"Mindestens {minimum:.1f} m Stammabstand einhalten.",
                        measured=distance,
                        allowed=minimum,
                        unit="m Mindestabstand",
                    )
                )
        for existing in scenario.existing_trees:
            distance = _distance_m(tree.position, existing.position, scenario.cell_size_m)
            if distance < config.min_existing_tree_distance_m:
                violations.append(
                    _violation(
                        ConstraintCode.EXISTING_TREE_CLEARANCE,
                        tree,
                        f"Der Abstand zum Bestandsbaum {existing.tree_id} ist zu klein.",
                        "Neuen Baum weiter vom Bestand verschieben.",
                        measured=distance,
                        allowed=config.min_existing_tree_distance_m,
                        unit="m Mindestabstand",
                    )
                )

    for index, left in enumerate(layout):
        for right in layout[index + 1 :]:
            distance = _distance_m(left.position, right.position, scenario.cell_size_m)
            if distance < config.min_new_tree_distance_m:
                violations.append(
                    _violation(
                        ConstraintCode.NEW_TREE_CLEARANCE,
                        right,
                        f"Der Abstand zum neuen Baum {left.tree_id} ist zu klein.",
                        "Neue Bäume weiter voneinander entfernen.",
                        measured=distance,
                        allowed=config.min_new_tree_distance_m,
                        unit="m Mindestabstand",
                    )
                )
    total_cost = layout_cost(layout, config)
    if total_cost > config.budget_units:
        violations.append(
            _violation(
                ConstraintCode.BUDGET_EXCEEDED,
                None,
                "Das synthetische Demonstrationsbudget wird überschritten.",
                "Günstigere Baumarten oder weniger Bäume wählen.",
                measured=total_cost,
                allowed=config.budget_units,
                unit="Demonstrationseinheiten",
            )
        )
    violations.sort(
        key=lambda item: (
            item.code.value,
            item.tree_id or "",
            item.position.row if item.position else -1,
            item.position.col if item.position else -1,
        )
    )
    fingerprint_payload = {
        "scenario_id": scenario.scenario_id,
        "cell_size_m": scenario.cell_size_m,
        "layout": [tree.model_dump(mode="json") for tree in layout],
        "rules": {
            key: value
            for key, value in config.model_dump(mode="json").items()
            if key.startswith("min_") or key in {"budget_units", "tree_costs"}
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return ConstraintResult(
        valid=not violations,
        violations=tuple(violations),
        total_cost_units=total_cost,
        budget_units=config.budget_units,
        constraint_fingerprint=fingerprint,
    )
