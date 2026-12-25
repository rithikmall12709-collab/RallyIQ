@echo off
setlocal
set SCRIPT_DIR=%~dp0
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%run_rallyiq.ps1" %*
set RALLYIQ_EXIT=%ERRORLEVEL%
if not "%RALLYIQ_EXIT%"=="0" (
  echo.
  echo RallyIQ did not start. Review the error above.
  pause
)
endlocal & exit /b %RALLYIQ_EXIT%
