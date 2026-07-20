$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    uv run urban-green-optimize --scenario data/scenarios/demo_city_square.json --backend jax --tree-count 6 --budget 30000 --seed 42 --output runs/optimized-demo --overwrite @args
}
finally {
    Pop-Location
}
