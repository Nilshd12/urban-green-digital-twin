"""Canonical Pydantic contracts for the deterministic simulation slice."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from urban_green_digital_twin.domain.enums import MaterialType, SimulationBackend, TreeSpecies

SCHEMA_VERSION = "1.0.0"
DISCLAIMER = (
    "Synthetic demonstration model of urban surface temperature; no real "
    "urban-climate forecast and not suitable for construction decisions."
)


class DomainModel(BaseModel):
    """Strict immutable base for externally visible domain contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GridPosition(DomainModel):
    """Zero-based row/column position; scenario validation checks upper bounds."""

    row: int = Field(ge=0)
    col: int = Field(ge=0)


class MaterialProperties(DomainModel):
    """Effective, synthetic surface-energy parameters."""

    material: MaterialType
    display_name: str = Field(min_length=1)
    absorptivity: float = Field(ge=0, le=1)
    heat_capacity_j_m2k: float = Field(gt=0)
    neighbor_exchange_w_m2k: float = Field(ge=0)
    air_exchange_w_m2k: float = Field(ge=0)
    surface_evap_factor: float = Field(ge=0, le=1)
    initial_offset_c: float


class TreeSpeciesProperties(DomainModel):
    """Synthetic canopy and cooling parameters for one tree-size class."""

    species: TreeSpecies
    display_name: str = Field(min_length=1)
    canopy_radius_m: float = Field(gt=0)
    canopy_density: float = Field(gt=0, le=1)
    evapotranspiration_factor: float = Field(ge=0, le=1)
    height_m: float = Field(gt=0)
    cost_units: float = Field(ge=0)


class TreePlacement(DomainModel):
    """One existing or explicitly supplied additional synthetic tree."""

    tree_id: str = Field(min_length=1, max_length=100)
    position: GridPosition
    species: TreeSpecies


class SimulationConfig(DomainModel):
    """Centrally configurable numerical and evaluation parameters."""

    start_hour: float = Field(default=8.0, ge=0, lt=24)
    end_hour: float = Field(default=20.0, gt=0, le=24)
    timestep_minutes: int = Field(default=30, gt=0)
    seed: int = 42
    backend: SimulationBackend = SimulationBackend.JAX
    dtype: str = Field(default="float32", pattern=r"^float32$")
    solar_peak_w_m2: float = Field(default=275.0, gt=0)
    vegetation_cooling_peak_w_m2: float = Field(default=65.0, ge=0)
    tree_cooling_peak_w_m2: float = Field(default=75.0, ge=0)
    max_evap_cooling_w_m2: float = Field(default=140.0, gt=0)
    max_shadow_length_m: float = Field(default=40.0, gt=0)
    min_sun_altitude_deg: float = Field(default=8.0, gt=0, lt=90)
    hot_threshold_c: float = 50.0
    stability_limit: float = Field(default=0.5, gt=0, le=1)

    @model_validator(mode="after")
    def validate_time_grid(self) -> Self:
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be greater than start_hour")
        duration_minutes = (self.end_hour - self.start_hour) * 60
        if not duration_minutes.is_integer() or int(duration_minutes) % self.timestep_minutes:
            raise ValueError("time range must contain an integer number of timesteps")
        return self

    @property
    def step_count(self) -> int:
        """Number of inclusive output timestamps."""
        return round((self.end_hour - self.start_hour) * 60 / self.timestep_minutes) + 1


class WeatherProfile(DomainModel):
    """Deterministic forcing at every simulation output timestamp."""

    hours: tuple[float, ...]
    ambient_temperature_c: tuple[float, ...]
    solar_intensity: tuple[float, ...]
    sun_direction_deg: tuple[float, ...]
    sun_altitude_deg: tuple[float, ...]

    @model_validator(mode="after")
    def validate_series(self) -> Self:
        lengths = {
            len(self.hours),
            len(self.ambient_temperature_c),
            len(self.solar_intensity),
            len(self.sun_direction_deg),
            len(self.sun_altitude_deg),
        }
        if len(lengths) != 1 or not self.hours:
            raise ValueError("weather series must have identical non-zero lengths")
        if any(b <= a for a, b in zip(self.hours, self.hours[1:], strict=False)):
            raise ValueError("weather hours must be strictly increasing")
        if any(not 0 <= value <= 1 for value in self.solar_intensity):
            raise ValueError("solar_intensity must stay within [0, 1]")
        return self


class UrbanScenario(DomainModel):
    """Fully materialized and shape-validated synthetic urban raster."""

    scenario_id: str = Field(min_length=1)
    schema_version: str = SCHEMA_VERSION
    name: str = Field(min_length=1)
    synthetic: bool
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    cell_size_m: float = Field(gt=0)
    material_grid: tuple[tuple[MaterialType, ...], ...]
    important_path_mask: tuple[tuple[bool, ...], ...]
    normal_path_mask: tuple[tuple[bool, ...], ...]
    plantable_mask: tuple[tuple[bool, ...], ...]
    utility_protection_mask: tuple[tuple[bool, ...], ...]
    restricted_mask: tuple[tuple[bool, ...], ...]
    relevant_outdoor_mask: tuple[tuple[bool, ...], ...]
    building_height_m: tuple[tuple[float, ...], ...]
    existing_trees: tuple[TreePlacement, ...] = ()
    material_properties: tuple[MaterialProperties, ...]
    tree_species: tuple[TreeSpeciesProperties, ...]
    default_config: SimulationConfig = Field(default_factory=SimulationConfig)

    @model_validator(mode="after")
    def validate_layers_and_catalogs(self) -> Self:
        if not self.synthetic:
            raise ValueError("only explicitly synthetic scenarios are accepted")
        layers = {
            "material_grid": self.material_grid,
            "important_path_mask": self.important_path_mask,
            "normal_path_mask": self.normal_path_mask,
            "plantable_mask": self.plantable_mask,
            "utility_protection_mask": self.utility_protection_mask,
            "restricted_mask": self.restricted_mask,
            "relevant_outdoor_mask": self.relevant_outdoor_mask,
            "building_height_m": self.building_height_m,
        }
        for name, layer in layers.items():
            if len(layer) != self.height or any(len(row) != self.width for row in layer):
                raise ValueError(f"{name} must have shape ({self.height}, {self.width})")
        material_ids = [item.material for item in self.material_properties]
        species_ids = [item.species for item in self.tree_species]
        if len(set(material_ids)) != len(MaterialType) or set(material_ids) != set(MaterialType):
            raise ValueError("material_properties must define every material exactly once")
        if len(set(species_ids)) != len(TreeSpecies) or set(species_ids) != set(TreeSpecies):
            raise ValueError("tree_species must define every species exactly once")
        seen: set[tuple[int, int]] = set()
        for tree in self.existing_trees:
            cell = (tree.position.row, tree.position.col)
            if not (0 <= cell[0] < self.height and 0 <= cell[1] < self.width):
                raise ValueError(f"existing tree {tree.tree_id} is outside the grid")
            if cell in seen:
                raise ValueError("existing tree trunk cells must be unique")
            seen.add(cell)
            if not self.plantable_mask[cell[0]][cell[1]]:
                raise ValueError(f"existing tree {tree.tree_id} must stand on a plantable cell")
        for row in range(self.height):
            for col in range(self.width):
                building = self.material_grid[row][col] is MaterialType.BUILDING
                if building != (self.building_height_m[row][col] > 0):
                    raise ValueError("BUILDING material and positive building height must coincide")
                if self.plantable_mask[row][col] and (
                    building
                    or self.important_path_mask[row][col]
                    or self.normal_path_mask[row][col]
                    or self.utility_protection_mask[row][col]
                    or self.restricted_mask[row][col]
                ):
                    raise ValueError("plantable cells may not overlap blocked surfaces")
                if self.relevant_outdoor_mask[row][col] == building:
                    raise ValueError("relevant_outdoor_mask must be exactly the non-building area")
        return self


class SimulationInput(DomainModel):
    """Validated request for one baseline or fixed-layout simulation."""

    scenario: UrbanScenario
    layout_id: str | None = Field(default=None, min_length=1, max_length=200)
    additional_trees: tuple[TreePlacement, ...] = ()
    config: SimulationConfig
    weather: WeatherProfile

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if len(self.weather.hours) != self.config.step_count:
            raise ValueError("weather length must equal the configured step count")
        ids = {tree.tree_id for tree in self.scenario.existing_trees}
        cells = {(tree.position.row, tree.position.col) for tree in self.scenario.existing_trees}
        for tree in self.additional_trees:
            row, col = tree.position.row, tree.position.col
            if tree.tree_id in ids:
                raise ValueError("tree IDs must be unique")
            ids.add(tree.tree_id)
            if not (0 <= row < self.scenario.height and 0 <= col < self.scenario.width):
                raise ValueError(f"additional tree {tree.tree_id} is outside the grid")
            if (row, col) in cells:
                raise ValueError("tree trunk cells must be unique")
            cells.add((row, col))
            if not self.scenario.plantable_mask[row][col]:
                raise ValueError(f"additional tree {tree.tree_id} is not on a plantable cell")
        return self


class TimeStepMetrics(DomainModel):
    """Metrics for one inclusive output timestamp."""

    hour: float
    mean_temperature_c: float
    max_temperature_c: float
    min_temperature_c: float
    hot_area_fraction: float
    hot_area_m2: float
    important_path_mean_temperature_c: float
    important_path_max_temperature_c: float
    important_path_shade_fraction: float


class SimulationMetrics(DomainModel):
    """Complete daily and time-resolved evaluation summary."""

    modeled_quantity: Literal["modeled_urban_surface_temperature"] = (
        "modeled_urban_surface_temperature"
    )
    time_series: tuple[TimeStepMetrics, ...]
    peak_mean_hour: float
    peak_mean_temperature_c: float
    peak_local_hour: float
    peak_local_temperature_c: float
    daily_mean_temperature_c: float
    daily_max_temperature_c: float
    daily_min_temperature_c: float
    surface_temperature_p95_c: float
    surface_temperature_p99_c: float
    mean_surface_temperature_12_18_c: float
    maximum_hot_area_m2: float = Field(ge=0)
    maximum_hot_area_fraction: float = Field(ge=0, le=1)
    hot_area_change_vs_baseline_m2: float
    cooling_effect_p95_c: float
    mean_cooling_in_influenced_cells_c: float
    important_path_mean_surface_temperature_12_18_c: float
    important_path_shade_fraction_12_18: float = Field(ge=0, le=1)
    final_mean_temperature_c: float
    final_max_temperature_c: float
    final_min_temperature_c: float
    maximum_cooling_effect_c: float
    average_cooling_effect_c: float
    existing_tree_count: int = Field(ge=0)
    added_tree_count: int = Field(ge=0)


class SimulationResult(BaseModel):
    """Numerical result plus externally serializable metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    schema_version: str = SCHEMA_VERSION
    modeled_quantity: Literal["modeled_urban_surface_temperature"] = (
        "modeled_urban_surface_temperature"
    )
    scenario_id: str
    backend: SimulationBackend
    seed: int
    dtype: str
    device: str
    hours: tuple[float, ...]
    temperatures_c: np.ndarray
    combined_shadow_fraction: np.ndarray
    building_shadow_fraction: np.ndarray
    tree_shadow_fraction: np.ndarray
    metrics: SimulationMetrics
    compile_duration_ms: float = Field(ge=0)
    execution_duration_ms: float = Field(ge=0)

    @field_validator(
        "temperatures_c",
        "combined_shadow_fraction",
        "building_shadow_fraction",
        "tree_shadow_fraction",
    )
    @classmethod
    def require_finite_float32_arrays(cls, value: np.ndarray) -> np.ndarray:
        array = np.asarray(value)
        if array.dtype != np.float32 or not np.all(np.isfinite(array)):
            raise ValueError("result arrays must be finite float32")
        return array

    @model_validator(mode="after")
    def validate_result_shapes(self) -> Self:
        expected = self.temperatures_c.shape
        if len(expected) != 3 or expected[0] != len(self.hours):
            raise ValueError("temperature shape must be (time, height, width)")
        for field in (
            self.combined_shadow_fraction,
            self.building_shadow_fraction,
            self.tree_shadow_fraction,
        ):
            if field.shape != expected:
                raise ValueError("all shadow arrays must match temperature shape")
            if np.min(field) < 0 or np.max(field) > 1:
                raise ValueError("shadow fractions must stay within [0, 1]")
        return self


class ArtifactRecord(DomainModel):
    """Manifest entry with relative path and SHA-256 checksum."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def require_relative_path(cls, value: str) -> str:
        if Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError("artifact paths must be safe and relative")
        return value.replace("\\", "/")


class SimulationArtifactManifest(DomainModel):
    """Integrity manifest for a complete simulation run directory."""

    schema_version: str = SCHEMA_VERSION
    project_version: str = Field(min_length=1)
    run_id: str
    created_at: datetime
    scenario_id: str
    layout_id: str | None = None
    backend: SimulationBackend
    seed: int
    grid_height: int = Field(gt=0)
    grid_width: int = Field(gt=0)
    time_step_count: int = Field(gt=0)
    status: str = Field(pattern=r"^(succeeded|failed)$")
    input_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifacts: tuple[ArtifactRecord, ...]
    disclaimer: str = DISCLAIMER
