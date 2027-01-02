@echo off
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" dashboard\launch_dashboard.py %*
) else (
  py -3.13 -c "import sys" >nul 2>nul
  if errorlevel 1 (
    python dashboard\launch_dashboard.py %*
  ) else (
    py -3.13 dashboard\launch_dashboard.py %*
  )
)
if errorlevel 1 (
  echo Dashboard could not start. See README.md for the Python 3.13 setup.
  pause
  exit /b 1
)
