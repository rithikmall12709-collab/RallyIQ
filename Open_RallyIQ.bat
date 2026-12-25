@echo off
setlocal
cd /d "%~dp0"
title RallyIQ

if not exist "app.py" (
  echo ERROR: app.py was not found.
  echo Move this launcher into the main RallyIQ folder, beside app.py.
  echo.
  pause
  exit /b 1
)

where py >nul 2>nul
if errorlevel 1 goto no_launcher

REM Use Python 3.14: the current OpenCV Windows wheels do not cover Python 3.15.
py -3.14 --version >nul 2>nul
if errorlevel 1 goto no_python314

if not exist ".venv-3.14\Scripts\python.exe" (
  echo Creating RallyIQ's Python 3.14 environment...
  py -3.14 -m venv .venv-3.14
  if errorlevel 1 goto setup_failed
)

set "RALLYIQ_PYTHON=.venv-3.14\Scripts\python.exe"
"%RALLYIQ_PYTHON%" -c "import streamlit, cv2, ultralytics, torch, pandas, scipy, sklearn" >nul 2>nul
if errorlevel 1 (
  echo Installing RallyIQ dependencies for Python 3.14. This is normally needed only once...
  "%RALLYIQ_PYTHON%" -m pip install --upgrade pip
  if errorlevel 1 goto setup_failed
  "%RALLYIQ_PYTHON%" -m pip install --prefer-binary -r requirements.txt
  if errorlevel 1 goto setup_failed
)

echo.
echo Starting RallyIQ with Python 3.14. Keep this window open while using the app.
echo Your browser should open automatically at http://localhost:8501
echo To stop RallyIQ, return here and press Ctrl+C.
echo.
"%RALLYIQ_PYTHON%" -m streamlit run app.py
if errorlevel 1 (
  echo.
  echo RallyIQ stopped with an error. Review the message above.
  pause
)
exit /b

:no_launcher
echo The Windows Python launcher 'py' was not found.
echo Install the Python install manager from https://www.python.org/downloads/windows/.
echo.
pause
exit /b 1

:no_python314
echo RallyIQ needs Python 3.14. Your existing Python 3.15 can stay installed.
echo Install Python 3.14 alongside it with this PowerShell command:
echo winget install --id Python.Python.3.14 --exact
echo.
pause
exit /b 1

:setup_failed
echo.
echo RallyIQ setup did not finish. Review the first error above.
echo This launcher uses Python 3.14 and prefers prebuilt packages.
echo If it fails again, send me the complete error text or a screenshot.
echo.
pause
exit /b 1
