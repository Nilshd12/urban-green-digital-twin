$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --backend jax --seed 42 --output runs/simulation_baseline --overwrite --summary
    uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --layout data/layouts/example_tree_layout.json --backend jax --seed 42 --output runs/simulation_layout --compare-to runs/simulation_baseline --overwrite --summary
}
finally {
    Pop-Location
}
