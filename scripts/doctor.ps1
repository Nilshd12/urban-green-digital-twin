$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repositoryRoot
try {
    if (Test-Path -LiteralPath '.env') {
        & uv run --env-file .env urban-green-doctor @args
    }
    else {
        & uv run urban-green-doctor @args
    }
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
