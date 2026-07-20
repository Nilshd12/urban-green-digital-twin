#!/usr/bin/env sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
exec uv run urban-green-optimize --scenario data/scenarios/demo_city_square.json --backend jax --tree-count 6 --budget 30000 --seed 42 --output runs/optimized-demo --overwrite "$@"
