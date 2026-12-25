@echo off
setlocal
cd /d "%~dp0"
call "%~dp0scripts\run_rallyiq.bat"
set RALLYIQ_EXIT=%ERRORLEVEL%
endlocal & exit /b %RALLYIQ_EXIT%
