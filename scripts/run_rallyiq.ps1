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
    throw 'Python launcher `py` was not found. Install the Python install manager from python.org.'
}

$PythonVersion = '3.14'
& py -3.14 --version *> $null
if ($LASTEXITCODE -ne 0) {
    throw 'RallyIQ uses Python 3.14 for its current Windows OpenCV/ML dependency set. Install it with: winget install --id Python.Python.3.14 --exact'
}

$VenvPath = Join-Path $RepoRoot '.venv-3.14'
$VenvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (Test-Path $VenvPython) {
    $ExistingPythonVersion = (& $VenvPython --version 2>&1 | Out-String).Trim()
    if ($ExistingPythonVersion -notmatch 'Python\s+3\.14(\.\d+)?$') {
        Write-Host "Recreating .venv-3.14: found '$ExistingPythonVersion'." -ForegroundColor Yellow
        Remove-Item -Path $VenvPath -Recurse -Force
    }
}
if (-not (Test-Path $VenvPython)) {
    Write-Host 'Creating RallyIQ Python 3.14 environment...' -ForegroundColor Cyan
    Invoke-Checked 'py' @('-3.14', '-m', 'venv', '.venv-3.14')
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
