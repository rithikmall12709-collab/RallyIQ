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

$PythonVersion = $null
foreach ($Candidate in @('3.14', '3.13', '3.12', '3.11')) {
    & py "-$Candidate" --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $PythonVersion = $Candidate
        break
    }
}
if (-not $PythonVersion) {
    throw 'No supported Python version was found. RallyIQ requires Python 3.11–3.14; install one from python.org.'
}

$VenvPath = Join-Path $RepoRoot '.venv'
$VenvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (Test-Path $VenvPython) {
    $ExistingPythonVersion = (& $VenvPython --version 2>&1 | Out-String).Trim()
    if ($ExistingPythonVersion -notmatch "Python\s+$([regex]::Escape($PythonVersion))(\.\d+)?$") {
        Write-Host "Recreating .venv: expected Python $PythonVersion, found '$ExistingPythonVersion'." -ForegroundColor Yellow
        Remove-Item -Path $VenvPath -Recurse -Force
    }
}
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
