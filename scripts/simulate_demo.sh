#!/usr/bin/env sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --backend jax --seed 42 --output runs/simulation_baseline --overwrite --summary
uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --layout data/layouts/example_tree_layout.json --backend jax --seed 42 --output runs/simulation_layout --compare-to runs/simulation_baseline --overwrite --summary
