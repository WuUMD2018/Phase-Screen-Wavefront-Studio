@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import numpy, scipy, matplotlib, PIL, threadpoolctl" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements-wfs.txt
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" wavefront_gui.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Wavefront Studio could not start. Read the error above.
pause
exit /b 1
