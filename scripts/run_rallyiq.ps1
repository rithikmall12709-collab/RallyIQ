[CmdletBinding()]
param(
    [switch]$ForceInstall
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $Executable $($Arguments -join ' ')"
    }
}

$PythonLauncher = Get-Command 'py' -ErrorAction SilentlyContinue
if (-not $PythonLauncher) {
    throw 'Python launcher `py` was not found. Install Python 3.11+ from python.org and enable the Python launcher.'
}

$PythonVersion = '3.14'
& py -3.14 --version *> $null
if ($LASTEXITCODE -ne 0) {
    $PythonVersion = '3'
    & py -3 --version *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'No usable Python installation was found. Install Python 3.11 or newer.'
    }
}

$VenvPath = Join-Path $RepoRoot '.venv'
$VenvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment with Python $PythonVersion..." -ForegroundColor Cyan
    Invoke-Checked 'py' @("-$PythonVersion", '-m', 'venv', '.venv')
}

$RequirementsPath = Join-Path $RepoRoot 'requirements.txt'
$RequirementsHash = (Get-FileHash -Path $RequirementsPath -Algorithm SHA256).Hash
$InstalledHashPath = Join-Path $VenvPath '.rallyiq-requirements-hash'
$InstalledHash = if (Test-Path $InstalledHashPath) { (Get-Content $InstalledHashPath -Raw).Trim() } else { '' }

if ($ForceInstall -or $InstalledHash -ne $RequirementsHash) {
    Write-Host 'Installing/updating RallyIQ dependencies...' -ForegroundColor Cyan
    Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-Checked $VenvPython @('-m', 'pip', 'install', '-r', 'requirements.txt')
    Set-Content -Path $InstalledHashPath -Value $RequirementsHash -NoNewline
}

Write-Host 'Starting RallyIQ at http://localhost:8501' -ForegroundColor Green
Write-Host 'Press Ctrl+C in this window to stop the app.' -ForegroundColor DarkGray
Invoke-Checked $VenvPython @('-m', 'streamlit', 'run', 'app.py', '--server.address', 'localhost')
