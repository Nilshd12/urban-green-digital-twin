#!/usr/bin/env sh
set -eu

repository_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repository_root"

if [ -f .env ]; then
    exec uv run --env-file .env urban-green-doctor "$@"
fi

exec uv run urban-green-doctor "$@"
