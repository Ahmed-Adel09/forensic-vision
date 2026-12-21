<#
.SYNOPSIS
    One-click launcher for the Forensic Vision AI offline visual triage workstation.

.DESCRIPTION
    Verifies backend and frontend dependencies, starts the FastAPI backend (127.0.0.1:8000)
    and Next.js frontend (localhost:3000), waits for the backend health endpoint, opens the
    default web browser, and cleans up both process trees cleanly on exit (Ctrl+C) or via .\stop.ps1.

.PARAMETER NoBrowser
    Skip automatically opening the web browser once services are ready.

.PARAMETER Detached
    Start both services in the background and return control to the shell.
    Stop them later by running .\stop.ps1.

.PARAMETER BackendPort
    Port for FastAPI / Uvicorn (default: 8000).

.PARAMETER FrontendPort
    Port for Next.js frontend (default: 3000).
#>

[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [switch]$Detached,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"
$UvicornExe = Join-Path $BackendDir ".venv\Scripts\uvicorn.exe"
$NodeModulesDir = Join-Path $FrontendDir "node_modules"
$CasesDir = Join-Path $RepoRoot "cases"
$LogsDir = Join-Path $CasesDir "logs"
$PidFile = Join-Path $CasesDir ".forensic_vision_pids.json"

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return }
    $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($null -eq $proc) { return }
    try {
        & taskkill.exe /PID $ProcessId /T /F 2>$null | Out-Null
    } catch {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
    }
}

function Test-HttpReady {
    param([string]$Url)
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400)
    } catch {
        return $false
    }
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor DarkCyan
Write-Host "  Forensic Vision AI - Offline Visual Triage Workstation" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor DarkCyan

# 1. Prerequisite checks
$missing = $false

if (-not (Test-Path -LiteralPath $UvicornExe -PathType Leaf)) {
    Write-Host "[MISSING] Backend Python environment not found at:" -ForegroundColor Red
    Write-Host "          $UvicornExe" -ForegroundColor Yellow
    Write-Host "          Run the following setup commands first:" -ForegroundColor Gray
    Write-Host "            cd backend" -ForegroundColor White
    Write-Host "            python -m venv .venv" -ForegroundColor White
    Write-Host "            .\.venv\Scripts\pip.exe install -r requirements.txt" -ForegroundColor White
    Write-Host ""
    $missing = $true
}

if (-not (Test-Path -LiteralPath $NodeModulesDir -PathType Container)) {
    Write-Host "[MISSING] Frontend Node dependencies not found at:" -ForegroundColor Red
    Write-Host "          $NodeModulesDir" -ForegroundColor Yellow
    Write-Host "          Run the following setup commands first:" -ForegroundColor Gray
    Write-Host "            cd frontend" -ForegroundColor White
    Write-Host "            npm install" -ForegroundColor White
    Write-Host ""
    $missing = $true
}

$NpmCmd = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
if ($null -eq $NpmCmd) {
    $NpmCmd = Get-Command "npm" -ErrorAction SilentlyContinue
}
if ($null -eq $NpmCmd) {
    Write-Host "[MISSING] Node.js / npm was not found on PATH." -ForegroundColor Red
    Write-Host "          Install Node.js 20+ and re-run .\start.ps1." -ForegroundColor Gray
    Write-Host ""
    $missing = $true
}

if ($missing) {
    exit 1
}

# 2. Clean up stale PID file or notify if already running
if (Test-Path -LiteralPath $PidFile) {
    try {
        $existing = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $alive = @()
        if ($existing.backend_pid -and (Get-Process -Id $existing.backend_pid -ErrorAction SilentlyContinue)) {
            $alive += "backend (PID $($existing.backend_pid))"
        }
        if ($existing.frontend_pid -and (Get-Process -Id $existing.frontend_pid -ErrorAction SilentlyContinue)) {
            $alive += "frontend (PID $($existing.frontend_pid))"
        }
        if ($alive.Count -gt 0) {
            Write-Host "[WARN] Existing Forensic Vision processes detected: $($alive -join ', ')." -ForegroundColor Yellow
            Write-Host "       Run .\stop.ps1 first to stop them cleanly." -ForegroundColor Yellow
            exit 1
        }
    } catch {
        # Ignore malformed stale PID file
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

$BackendOutLog = Join-Path $LogsDir "backend.stdout.log"
$BackendErrLog = Join-Path $LogsDir "backend.stderr.log"
$FrontendOutLog = Join-Path $LogsDir "frontend.stdout.log"
$FrontendErrLog = Join-Path $LogsDir "frontend.stderr.log"

$BackendUrl = "http://127.0.0.1:$BackendPort"
$HealthUrl = "$BackendUrl/api/health"
$FrontendUrl = "http://localhost:$FrontendPort"

$backendProc = $null
$frontendProc = $null
$keepRunningDetached = $false

function Cleanup-Services {
    Write-Host ""
    Write-Host "[STOP] Shutting down Forensic Vision services..." -ForegroundColor Yellow
    if ($null -ne $frontendProc) {
        Stop-ProcessTree -ProcessId $frontendProc.Id
    }
    if ($null -ne $backendProc) {
        Stop-ProcessTree -ProcessId $backendProc.Id
    }
    if (Test-Path -LiteralPath $PidFile) {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[OK]   Backend and frontend stopped cleanly." -ForegroundColor Green
}

try {
    # 3. Launch FastAPI Backend
    Write-Host "[START] Launching FastAPI backend on $BackendUrl ..." -ForegroundColor Cyan
    $backendProc = Start-Process `
        -FilePath $UvicornExe `
        -ArgumentList @("app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort") `
        -WorkingDirectory $BackendDir `
        -RedirectStandardOutput $BackendOutLog `
        -RedirectStandardError $BackendErrLog `
        -WindowStyle Hidden `
        -PassThru

    # 4. Launch Next.js Frontend
    Write-Host "[START] Launching Next.js frontend on $FrontendUrl ..." -ForegroundColor Cyan
    $frontendProc = Start-Process `
        -FilePath $NpmCmd.Source `
        -ArgumentList @("run", "dev", "--", "-p", "$FrontendPort") `
        -WorkingDirectory $FrontendDir `
        -RedirectStandardOutput $FrontendOutLog `
        -RedirectStandardError $FrontendErrLog `
        -WindowStyle Hidden `
        -PassThru

    # Persist PIDs for stop.ps1
    $pidPayload = [ordered]@{
        started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
        backend_pid    = $backendProc.Id
        frontend_pid   = $frontendProc.Id
        backend_port   = $BackendPort
        frontend_port  = $FrontendPort
    }
    $pidPayload | ConvertTo-Json | Set-Content -LiteralPath $PidFile -Encoding UTF8

    # 5. Wait for FastAPI health endpoint
    Write-Host -NoNewline "[WAIT]  Waiting for FastAPI health check ($HealthUrl)" -ForegroundColor Gray
    $backendReady = $false
    $backendDeadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $backendDeadline) {
        if ($backendProc.HasExited) {
            Write-Host ""
            Write-Host "[ERROR] Backend exited prematurely (exit code $($backendProc.ExitCode))." -ForegroundColor Red
            if (Test-Path -LiteralPath $BackendErrLog) {
                Write-Host "--- backend.stderr.log ---" -ForegroundColor DarkRed
                Get-Content -LiteralPath $BackendErrLog -Tail 25
            }
            throw "FastAPI backend failed to start."
        }
        if (Test-HttpReady -Url $HealthUrl) {
            $backendReady = $true
            break
        }
        Write-Host -NoNewline "." -ForegroundColor Gray
        Start-Sleep -Milliseconds 500
    }
    Write-Host ""

    if (-not $backendReady) {
        throw "Timed out waiting for FastAPI backend health endpoint at $HealthUrl."
    }
    Write-Host "[OK]    FastAPI backend is healthy at $BackendUrl (PID $($backendProc.Id))" -ForegroundColor Green

    # 6. Wait briefly for Next.js frontend before opening browser
    Write-Host -NoNewline "[WAIT]  Waiting for Next.js frontend ($FrontendUrl)" -ForegroundColor Gray
    $frontendReady = $false
    $frontendDeadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $frontendDeadline) {
        if ($frontendProc.HasExited) {
            Write-Host ""
            Write-Host "[ERROR] Frontend exited prematurely (exit code $($frontendProc.ExitCode))." -ForegroundColor Red
            if (Test-Path -LiteralPath $FrontendErrLog) {
                Write-Host "--- frontend.stderr.log ---" -ForegroundColor DarkRed
                Get-Content -LiteralPath $FrontendErrLog -Tail 25
            }
            throw "Next.js frontend failed to start."
        }
        if (Test-HttpReady -Url $FrontendUrl) {
            $frontendReady = $true
            break
        }
        Write-Host -NoNewline "." -ForegroundColor Gray
        Start-Sleep -Milliseconds 500
    }
    Write-Host ""

    if ($frontendReady) {
        Write-Host "[OK]    Next.js frontend is live at $FrontendUrl (PID $($frontendProc.Id))" -ForegroundColor Green
    } else {
        Write-Host "[WARN]  Next.js is still compiling; opening $FrontendUrl anyway." -ForegroundColor Yellow
    }

    if (-not $NoBrowser) {
        Write-Host "[OPEN]  Opening $FrontendUrl in default browser..." -ForegroundColor Cyan
        Start-Process $FrontendUrl
    }

    Write-Host ""
    Write-Host "  Workstation UI : $FrontendUrl" -ForegroundColor White
    Write-Host "  Backend API    : $BackendUrl/docs" -ForegroundColor White
    Write-Host "  Logs           : $LogsDir" -ForegroundColor DarkGray
    Write-Host ""

    if ($Detached) {
        $keepRunningDetached = $true
        Write-Host "[READY] Running in detached mode. Stop both servers anytime with: .\stop.ps1" -ForegroundColor Green
        exit 0
    }

    Write-Host "Press Ctrl+C to stop both servers cleanly (or run .\stop.ps1 from another terminal)." -ForegroundColor Yellow

    while ($true) {
        if ($backendProc.HasExited) {
            Write-Host "[WARN] Backend process exited unexpectedly (code $($backendProc.ExitCode))." -ForegroundColor Red
            break
        }
        if ($frontendProc.HasExited) {
            Write-Host "[WARN] Frontend process exited unexpectedly (code $($frontendProc.ExitCode))." -ForegroundColor Red
            break
        }
        Start-Sleep -Milliseconds 600
    }
} catch {
    Write-Host "[ERROR] $_" -ForegroundColor Red
    exit 1
} finally {
    if (-not $keepRunningDetached) {
        Cleanup-Services
    }
}
