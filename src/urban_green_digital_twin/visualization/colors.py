"""Central, presentation-safe colors for maps and charts."""

from urban_green_digital_twin.domain.enums import MaterialType

MATERIAL_COLORS: dict[MaterialType, str] = {
    MaterialType.BUILDING: "#58616b",
    MaterialType.ASPHALT: "#343a40",
    MaterialType.PAVING: "#a89f91",
    MaterialType.GRASS: "#79a95b",
    MaterialType.PLANTING_AREA: "#3f7d4b",
    MaterialType.SOIL: "#a97945",
}

TEMPERATURE_SCALE = [
    [0.0, "#253494"],
    [0.2, "#2c7fb8"],
    [0.4, "#41b6c4"],
    [0.6, "#ffffb2"],
    [0.8, "#fe9929"],
    [1.0, "#cc1e1e"],
]

DIFFERENCE_SCALE = [[0.0, "#2166ac"], [0.5, "#f7f7f7"], [1.0, "#b2182b"]]
SHADOW_SCALE = [[0.0, "#f7f7f7"], [1.0, "#17202a"]]
