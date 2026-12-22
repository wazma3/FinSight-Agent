$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Install and start Docker Desktop first.' }
    if (-not (Test-Path -LiteralPath '.env') -and -not $env:POSTGRES_PASSWORD) {
        $bytes = New-Object byte[] 32
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        $password = [Convert]::ToBase64String($bytes)
        Set-Content -LiteralPath '.env' -Encoding ascii -Value "POSTGRES_PASSWORD=$password"
        Write-Host 'Created a local .env. Keep it private and retain it with your data volume.'
    }
    docker compose up -d --build --wait --wait-timeout 180
    if ($LASTEXITCODE -ne 0) { throw 'Startup failed. Check Docker Desktop and docker compose logs --tail 60.' }
    docker compose exec -T api python -m research.smoke
    if ($LASTEXITCODE -ne 0) { throw 'End-to-end check failed. Check docker compose logs --tail 60 api worker.' }
    Start-Process 'http://127.0.0.1:8766/'
} finally { Pop-Location }
