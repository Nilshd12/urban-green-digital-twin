#!/usr/bin/env sh
set -eu

if [ -f .env ]; then
    exec uv run --env-file .env urban-green-ui "$@"
fi
exec uv run urban-green-ui "$@"
