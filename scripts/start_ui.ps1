$ErrorActionPreference = "Stop"

if (Test-Path -LiteralPath ".env") {
    & uv run --env-file .env urban-green-ui @args
} else {
    & uv run urban-green-ui @args
}
exit $LASTEXITCODE
