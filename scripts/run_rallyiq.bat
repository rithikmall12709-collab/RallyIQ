@echo off
setlocal
set SCRIPT_DIR=%~dp0
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%run_rallyiq.ps1" %*
if errorlevel 1 (
  echo.
  echo RallyIQ did not start. Review the error above.
  pause
)
endlocal
