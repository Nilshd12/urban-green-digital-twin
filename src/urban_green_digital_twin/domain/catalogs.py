"""Central synthetic material and tree-species catalogs."""

from urban_green_digital_twin.domain.enums import MaterialType, TreeSpecies
from urban_green_digital_twin.domain.models import MaterialProperties, TreeSpeciesProperties


def default_material_catalog() -> tuple[MaterialProperties, ...]:
    """Return effective parameters used by the demonstration model."""
    values = {
        MaterialType.BUILDING: ("Building roof", 0.72, 220_000, 3.0, 4.2, 0.00, 1.5),
        MaterialType.ASPHALT: ("Asphalt", 0.92, 180_000, 4.0, 4.8, 0.00, 2.0),
        MaterialType.PAVING: ("Paving", 0.78, 165_000, 4.5, 5.4, 0.02, 1.0),
        MaterialType.GRASS: ("Grass", 0.45, 145_000, 5.0, 6.0, 0.38, -1.0),
        MaterialType.PLANTING_AREA: ("Planting area", 0.40, 135_000, 5.5, 6.6, 0.55, -1.3),
        MaterialType.SOIL: ("Soil", 0.60, 155_000, 4.0, 5.4, 0.15, 0.0),
    }
    return tuple(
        MaterialProperties(
            material=material,
            display_name=item[0],
            absorptivity=item[1],
            heat_capacity_j_m2k=item[2],
            neighbor_exchange_w_m2k=item[3],
            air_exchange_w_m2k=item[4],
            surface_evap_factor=item[5],
            initial_offset_c=item[6],
        )
        for material, item in values.items()
    )


def default_tree_catalog() -> tuple[TreeSpeciesProperties, ...]:
    """Return three clearly distinct, synthetic tree-size classes."""
    return (
        TreeSpeciesProperties(
            species=TreeSpecies.SMALL,
            display_name="Small canopy tree",
            canopy_radius_m=2.5,
            canopy_density=0.35,
            evapotranspiration_factor=0.35,
            height_m=5.0,
            cost_units=1.0,
        ),
        TreeSpeciesProperties(
            species=TreeSpecies.MEDIUM,
            display_name="Medium canopy tree",
            canopy_radius_m=4.0,
            canopy_density=0.45,
            evapotranspiration_factor=0.50,
            height_m=8.0,
            cost_units=1.5,
        ),
        TreeSpeciesProperties(
            species=TreeSpecies.LARGE,
            display_name="Large canopy tree",
            canopy_radius_m=5.5,
            canopy_density=0.55,
            evapotranspiration_factor=0.60,
            height_m=11.0,
            cost_units=2.2,
        ),
    )
