@echo off
setlocal
cd /d "%~dp0"
title RallyIQ Live Camera

if not exist "scripts\live_camera.py" (
  echo ERROR: scripts\live_camera.py was not found.
  echo Keep this launcher in the main RallyIQ folder.
  pause
  exit /b 1
)

if not exist ".venv-3.14\Scripts\python.exe" (
  echo RallyIQ's Python 3.14 environment was not found.
  echo Double-click Open_RallyIQ.bat once to set up the main application first.
  pause
  exit /b 1
)

echo Starting RallyIQ live camera mode...
echo Keep the camera stationary and the court empty during TrackNet background warm-up.
echo Press Q or ESC in the camera window to close.
echo.
".venv-3.14\Scripts\python.exe" scripts\live_camera.py --camera 0
if errorlevel 1 (
  echo.
  echo Live camera stopped with an error. Check the message above.
  pause
)
