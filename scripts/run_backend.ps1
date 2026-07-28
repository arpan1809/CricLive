# Start CricLive backend (can be run from anywhere)
param(
    [int]$Port = 8001,
    [switch]$Force
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $ProjectRoot
Set-Location $ProjectRoot

function Get-PortOwner($port) {
    $line = netstat -ano | Select-String ":$port\s" | Select-String "LISTENING" | Select-Object -First 1
    if ($line -match '\s(\d+)\s*$') { return [int]$Matches[1] }
    return $null
}

$owner = Get-PortOwner $Port
if ($owner) {
    $proc = Get-Process -Id $owner -ErrorAction SilentlyContinue
    $name = if ($proc) { $proc.ProcessName } else { "unknown" }
    if ($Force) {
        Write-Host "Port $Port in use by PID $owner ($name). Stopping..."
        Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
    } else {
        Write-Host "Port $Port is already in use by PID $owner ($name)."
        Write-Host "Backend may already be running: http://127.0.0.1:$Port/health"
        Write-Host "To restart, run: .\scripts\run_backend.ps1 -Force"
        exit 0
    }
}

Write-Host "Starting backend on http://127.0.0.1:$Port"
python -m uvicorn backend.main:app --reload --port $Port
