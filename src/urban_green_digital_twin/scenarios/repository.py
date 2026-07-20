"""Load compact, synthetic JSON scenario definitions into validated raster models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from urban_green_digital_twin.domain.catalogs import (
    default_material_catalog,
    default_tree_catalog,
)
from urban_green_digital_twin.domain.enums import MaterialType
from urban_green_digital_twin.domain.models import (
    SimulationConfig,
    TreePlacement,
    UrbanScenario,
)


class RectRegion(BaseModel):
    """Half-open rectangular raster region."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_start: int = Field(ge=0)
    row_end: int = Field(gt=0)
    col_start: int = Field(ge=0)
    col_end: int = Field(gt=0)
    material: MaterialType | None = None
    height_m: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_bounds_order(self) -> RectRegion:
        if self.row_end <= self.row_start or self.col_end <= self.col_start:
            raise ValueError("region end coordinates must exceed start coordinates")
        return self


class ScenarioFile(BaseModel):
    """Compact source schema; raster masks are materialized deterministically."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str
    scenario_id: str
    name: str
    synthetic: bool
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    cell_size_m: float = Field(gt=0)
    default_material: MaterialType
    material_regions: tuple[RectRegion, ...]
    building_regions: tuple[RectRegion, ...]
    important_path_regions: tuple[RectRegion, ...]
    normal_path_regions: tuple[RectRegion, ...]
    plantable_regions: tuple[RectRegion, ...]
    utility_protection_regions: tuple[RectRegion, ...]
    restricted_regions: tuple[RectRegion, ...]
    existing_trees: tuple[TreePlacement, ...]
    simulation_config: SimulationConfig = Field(default_factory=SimulationConfig)


def _empty(height: int, width: int, value: object) -> list[list[object]]:
    return [[value for _ in range(width)] for _ in range(height)]


def _cells(region: RectRegion, height: int, width: int) -> list[tuple[int, int]]:
    if region.row_end > height or region.col_end > width:
        raise ValueError("region exceeds scenario dimensions")
    return [
        (row, col)
        for row in range(region.row_start, region.row_end)
        for col in range(region.col_start, region.col_end)
    ]


def _paint_mask(
    mask: list[list[object]], regions: tuple[RectRegion, ...], height: int, width: int
) -> None:
    for region in regions:
        for row, col in _cells(region, height, width):
            mask[row][col] = True


def load_scenario(path: Path) -> UrbanScenario:
    """Load and fully validate one explicitly synthetic scenario JSON file."""
    source = ScenarioFile.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if not source.synthetic:
        raise ValueError("scenario source must be marked synthetic")

    materials = _empty(source.height, source.width, source.default_material)
    heights = _empty(source.height, source.width, 0.0)
    occupied: set[tuple[int, int]] = set()
    for region in source.material_regions:
        if region.material is None or region.material is MaterialType.BUILDING:
            raise ValueError("material regions require a non-building material")
        for row, col in _cells(region, source.height, source.width):
            if (row, col) in occupied:
                raise ValueError("primary material regions must not overlap")
            occupied.add((row, col))
            materials[row][col] = region.material
    for region in source.building_regions:
        if region.height_m is None:
            raise ValueError("building regions require height_m")
        for row, col in _cells(region, source.height, source.width):
            if (row, col) in occupied:
                raise ValueError("buildings must not overlap material regions")
            occupied.add((row, col))
            materials[row][col] = MaterialType.BUILDING
            heights[row][col] = region.height_m

    important = _empty(source.height, source.width, False)
    normal = _empty(source.height, source.width, False)
    plantable = _empty(source.height, source.width, False)
    utility = _empty(source.height, source.width, False)
    restricted = _empty(source.height, source.width, False)
    _paint_mask(important, source.important_path_regions, source.height, source.width)
    _paint_mask(normal, source.normal_path_regions, source.height, source.width)
    _paint_mask(plantable, source.plantable_regions, source.height, source.width)
    _paint_mask(utility, source.utility_protection_regions, source.height, source.width)
    _paint_mask(restricted, source.restricted_regions, source.height, source.width)
    relevant = _empty(source.height, source.width, True)
    for row in range(source.height):
        for col in range(source.width):
            building = materials[row][col] is MaterialType.BUILDING
            relevant[row][col] = not building
            if plantable[row][col] and (
                building
                or important[row][col]
                or normal[row][col]
                or utility[row][col]
                or restricted[row][col]
            ):
                raise ValueError("plantable source regions overlap a blocked cell")

    return UrbanScenario(
        scenario_id=source.scenario_id,
        schema_version=source.schema_version,
        name=source.name,
        synthetic=source.synthetic,
        width=source.width,
        height=source.height,
        cell_size_m=source.cell_size_m,
        material_grid=materials,
        important_path_mask=important,
        normal_path_mask=normal,
        plantable_mask=plantable,
        utility_protection_mask=utility,
        restricted_mask=restricted,
        relevant_outdoor_mask=relevant,
        building_height_m=heights,
        existing_trees=source.existing_trees,
        material_properties=default_material_catalog(),
        tree_species=default_tree_catalog(),
        default_config=source.simulation_config,
    )


def scenario_fingerprint(scenario: UrbanScenario) -> str:
    """Return a stable SHA-256 over the canonical resolved scenario."""
    payload = scenario.model_dump_json(exclude_none=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_tree_layout(path: Path) -> tuple[TreePlacement, ...]:
    """Load a fixed, non-optimized example layout from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(payload) != {"schema_version", "layout_id", "synthetic", "trees"}:
        raise ValueError("layout has unexpected or missing top-level fields")
    if payload["synthetic"] is not True:
        raise ValueError("layout must be marked synthetic")
    return tuple(TreePlacement.model_validate(item) for item in payload["trees"])
