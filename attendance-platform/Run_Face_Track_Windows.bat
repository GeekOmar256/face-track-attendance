@echo off
setlocal
title Face Track - desktop setup and run
cd /d "%~dp0" || goto failed

echo [1/5] Preparing Python environment...
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" py -3.10 -m venv .venv >nul 2>&1
    if not exist ".venv\Scripts\python.exe" python -m venv .venv >nul 2>&1
)
if not exist ".venv\Scripts\python.exe" (
    echo Python was not found. Install Python 3.10 or 3.12, then double-click this file again.
    goto failed
)
set "APP_PY=.venv\Scripts\python.exe"

echo [2/5] Installing desktop libraries...
"%APP_PY%" -m pip install -r requirements-desktop.txt
if errorlevel 1 goto failed

echo [3/5] Downloading YuNet and SFace models...
"%APP_PY%" download_models.py
if errorlevel 1 goto failed

echo [4/5] Preparing optional dlib recognition...
"%APP_PY%" -c "import dlib" >nul 2>&1
if errorlevel 1 (
    "%APP_PY%" -m pip install -r requirements-dlib.txt
    if errorlevel 1 echo dlib could not be installed. Haar, YuNet, LBPH and SFace remain available.
)
"%APP_PY%" -c "import dlib" >nul 2>&1
if not errorlevel 1 (
    "%APP_PY%" download_models.py --dlib
    if errorlevel 1 echo dlib model download is incomplete. Run this file again to retry.
)

echo [5/5] Checking models and starting Face Track...
"%APP_PY%" doctor.py
echo.
echo Opening http://127.0.0.1:8000/ in a browser. Keep this window open.
echo Press Ctrl+C here to stop Face Track.
echo.
start "" /min powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://127.0.0.1:8000/'"
"%APP_PY%" app.py --host 127.0.0.1 --port 8000
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Setup or startup failed. Read the error above, then try again.
pause
exit /b 1
