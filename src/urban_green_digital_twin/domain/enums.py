"""Stable domain enumerations for scenarios and simulations."""

from enum import StrEnum


class MaterialType(StrEnum):
    """Primary material assigned to each grid cell."""

    BUILDING = "BUILDING"
    ASPHALT = "ASPHALT"
    PAVING = "PAVING"
    GRASS = "GRASS"
    PLANTING_AREA = "PLANTING_AREA"
    SOIL = "SOIL"


class TreeSpecies(StrEnum):
    """Synthetic tree-size classes used by the demonstration."""

    SMALL = "SMALL"
    MEDIUM = "MEDIUM"
    LARGE = "LARGE"


class SimulationBackend(StrEnum):
    """Explicitly selectable numerical backends; no automatic fallback exists."""

    JAX = "jax"
    NUMPY = "numpy"
