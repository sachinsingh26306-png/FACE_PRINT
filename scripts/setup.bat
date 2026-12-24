@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo ==================================================
echo FACEPRINT — Phase 1 Environment Setup
echo ==================================================

if not exist "backend\.venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment...
    python -m venv backend\.venv
    if errorlevel 1 (
        echo [ERROR] Failed to create Python virtual environment.
        exit /b 1
    )
) else (
    echo [1/4] Python virtual environment already exists.
)

echo [2/4] Installing backend dependencies...
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install backend dependencies.
    exit /b 1
)

echo [3/4] Downloading and verifying OpenCV Zoo models...
backend\.venv\Scripts\python.exe scripts\download_models.py
if errorlevel 1 (
    echo [ERROR] Model setup or verification failed.
    exit /b 1
)

echo [4/4] Installing frontend dependencies...
pushd frontend
call npm install
set FRONTEND_RC=!errorlevel!
popd
if not "!FRONTEND_RC!"=="0" (
    echo [ERROR] Failed to install frontend dependencies.
    exit /b 1
)

echo ==================================================
echo Setup complete. Run scripts\start.bat to launch.
echo ==================================================
exit /b 0
