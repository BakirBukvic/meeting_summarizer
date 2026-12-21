# One-step setup for Windows (PowerShell).  Usage:  .\scripts\install.ps1 [local|cloud]
# Same steps as install.sh: checks uv and ffmpeg (installs nothing system-wide),
# installs the base environment into .\.venv, runs `meeting-summarizer init`,
# and for local mode asks before downloading the local model packages.
# NOTE: written from documentation; not yet run on a Windows machine.
param([ValidateSet("", "local", "cloud")][string]$Mode = "")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$missing = $false
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/"
    $missing = $true
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "ffmpeg is not installed. Install it with: winget install Gyan.FFmpeg"
    $missing = $true
}
if ($missing) { exit 1 }

function Ms { uv run --no-sync meeting-summarizer @args }

$haveLocal = $false
if (Test-Path .venv) {
    uv run --no-sync python -c "import faster_whisper" 2>$null
    $haveLocal = ($LASTEXITCODE -eq 0)
}
if (-not $haveLocal) {
    Write-Host "Installing the base environment (small)..."
    uv sync
}

$configFile = uv run --no-sync python -c "from meeting_summarizer.config import config_file; print(config_file())"
if (Test-Path $configFile) {
    Write-Host "Settings file already exists; keeping it."
} else {
    if ($Mode) { Ms init --mode $Mode } else { Ms init }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$mode = uv run --no-sync python -c "from meeting_summarizer.config import CONFIG; print(CONFIG.mode)"
if ($mode -eq "local") {
    if ($haveLocal) {
        uv sync --extra local
    } else {
        $freeGb = [math]::Floor((Get-PSDrive -Name (Get-Location).Drive.Name).Free / 1GB)
        Write-Host ""
        Write-Host "Local mode downloads about 8.5 GB of Python packages into .\.venv now,"
        Write-Host "and the speech and LLM models on first use. Free disk here: $freeGb GB."
        if ($freeGb -lt 15) {
            Write-Host "That is less than 15 GB free, so nothing was downloaded. Free up space and run this script again,"
            Write-Host "or switch to cloud mode: meeting-summarizer init --mode cloud --force"
            exit 1
        }
        $answer = Read-Host "Download now? [y/N]"
        if ($answer -match "^(y|yes)$") { uv sync --extra local } else { Write-Host "Nothing downloaded. Run this script again when ready."; exit 0 }
    }
}

Write-Host ""
Ms doctor
Write-Host ""
Write-Host "Start it:           uv run --no-sync meeting-summarizer daemon"
Write-Host "Start at login:     uv run --no-sync meeting-summarizer autostart install"
