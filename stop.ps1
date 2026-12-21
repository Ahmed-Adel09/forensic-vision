<#
.SYNOPSIS
    Cleanly stops Forensic Vision AI backend and frontend processes launched by .\start.ps1.

.PARAMETER ForcePorts
    Also terminate any listener currently bound to BackendPort (8000) or FrontendPort (3000)
    even if no PID file is present.
#>

[CmdletBinding()]
param(
    [switch]$ForcePorts,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$PidFile = Join-Path $RepoRoot "cases\.forensic_vision_pids.json"

function Stop-ProcessTree {
    param(
        [int]$ProcessId,
        [string]$Label
    )
    if ($ProcessId -le 0) { return $false }
    $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($null -eq $proc) { return $false }

    Write-Host "[STOP] Stopping $Label (PID $ProcessId)..." -ForegroundColor Yellow
    try {
        & taskkill.exe /PID $ProcessId /T /F 2>$null | Out-Null
    } catch {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
    }
    return $true
}

$stoppedAny = $false

if (Test-Path -LiteralPath $PidFile) {
    try {
        $data = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        if ($data.frontend_pid) {
            if (Stop-ProcessTree -ProcessId ([int]$data.frontend_pid) -Label "Next.js frontend") {
                $stoppedAny = $true
            }
        }
        if ($data.backend_pid) {
            if (Stop-ProcessTree -ProcessId ([int]$data.backend_pid) -Label "FastAPI backend") {
                $stoppedAny = $true
            }
        }
    } catch {
        Write-Host "[WARN] Could not parse PID file ($PidFile): $_" -ForegroundColor Yellow
    } finally {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }
}

if ($ForcePorts -or -not $stoppedAny) {
    foreach ($entry in @(
        @{ Port = $BackendPort; Label = "port $BackendPort listener" },
        @{ Port = $FrontendPort; Label = "port $FrontendPort listener" }
    )) {
        try {
            $conns = Get-NetTCPConnection -LocalPort $entry.Port -State Listen -ErrorAction SilentlyContinue
            if ($conns) {
                $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
                foreach ($ownerPid in $pids) {
                    $proc = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
                    if ($null -eq $proc) { continue }
                    if ($ForcePorts -or $proc.ProcessName -in @("python", "python3", "uvicorn", "node")) {
                        if (Stop-ProcessTree -ProcessId $ownerPid -Label "$($proc.ProcessName) ($($entry.Label))") {
                            $stoppedAny = $true
                        }
                    }
                }
            }
        } catch {
            # Get-NetTCPConnection may not be available in restricted shells
        }
    }
}

if ($stoppedAny) {
    Write-Host "[OK]   Forensic Vision services stopped cleanly." -ForegroundColor Green
} else {
    Write-Host "[INFO] No running Forensic Vision processes found." -ForegroundColor Gray
}
