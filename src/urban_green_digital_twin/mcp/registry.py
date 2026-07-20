"""Allowlisted local IDs and path-confinement for MCP domain tools."""

from __future__ import annotations

from pathlib import Path

from urban_green_digital_twin.domain.models import TreePlacement
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = {
    "demo-city-square": Path("data/scenarios/demo_city_square.json"),
    "demo-city-square-v1": Path("data/scenarios/demo_city_square.json"),
}
LAYOUTS = {"fixed-example-six-trees-v1": Path("data/layouts/example_tree_layout.json")}


def _confined(root: Path, relative: Path) -> Path:
    base = (PROJECT_ROOT / root).resolve()
    target = (base / relative).resolve()
    if target != base and base not in target.parents:
        raise ValueError("PATH_NOT_ALLOWED: path traversal is forbidden")
    return target


def scenario_by_id(scenario_id: str):
    """Load one registered synthetic scenario without user-controlled paths."""
    relative = SCENARIOS.get(scenario_id)
    if relative is None:
        raise ValueError(f"SCENARIO_NOT_FOUND: {scenario_id}")
    return load_scenario(_confined(Path("."), relative))


def layout_by_id(
    layout_id: str | None, trees: tuple[TreePlacement, ...]
) -> tuple[TreePlacement, ...]:
    """Resolve an inline validated layout or one allowlisted layout ID."""
    if trees:
        if layout_id is not None:
            raise ValueError("INVALID_INPUT: provide layout_id or trees, not both")
        return trees
    if layout_id is None:
        return ()
    relative = LAYOUTS.get(layout_id)
    if relative is None:
        raise ValueError(f"ARTIFACT_NOT_FOUND: unknown layout_id {layout_id}")
    return load_tree_layout(_confined(Path("."), relative))


def mcp_run_directory(run_id: str) -> Path:
    return _confined(Path("runs/mcp"), Path(run_id))


def export_path(filename: str) -> Path:
    return _confined(Path("exports"), Path(filename))
