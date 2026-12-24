@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo Faceprint v1.0.0
echo ==================================================

if not exist "backend\.venv\Scripts\python.exe" (
    echo [ERROR] Python environment not found.
    echo Run scripts\setup.bat once to install dependencies and download models.
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [INFO] Production frontend build not found. Building once...
    if not exist "frontend\node_modules" (
        echo [ERROR] Frontend dependencies not found. Run scripts\setup.bat first.
        pause
        exit /b 1
    )
    pushd "frontend"
    call npm run build
    set BUILD_RC=!errorlevel!
    popd
    if not "!BUILD_RC!"=="0" (
        echo [ERROR] Frontend build failed.
        pause
        exit /b 1
    )
)

rem Check if Faceprint is already running safely (handle double-launch)
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.service -eq 'Faceprint API') { exit 0 } else { exit 1 } } catch { exit 1 }"
if "!errorlevel!"=="0" (
    echo Faceprint is already running. Opening browser...
    start "" "http://127.0.0.1:8000/"
    exit /b 0
)

if not exist ".faceprint" mkdir ".faceprint"

echo Starting local Faceprint server on http://127.0.0.1:8000 ...
powershell -NoProfile -Command "$py = Join-Path (Get-Location) 'backend\.venv\Scripts\python.exe'; $bd = Join-Path (Get-Location) 'backend'; $logOut = Join-Path (Get-Location) '.faceprint\backend.out.log'; $logErr = Join-Path (Get-Location) '.faceprint\backend.err.log'; $pidFile = Join-Path (Get-Location) '.faceprint\backend.pid'; $p = Start-Process -FilePath $py -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $bd -WindowStyle Hidden -PassThru -RedirectStandardOutput $logOut -RedirectStandardError $logErr; $p.Id | Set-Content $pidFile"

echo Waiting for backend health confirmation...
set READY=0
for /l %%i in (1,1,30) do (
    if "!READY!"=="0" (
        powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.database_connected -eq $true) { exit 0 } else { exit 1 } } catch { exit 1 }"
        if "!errorlevel!"=="0" (
            set READY=1
        ) else (
            powershell -NoProfile -Command "Start-Sleep -Milliseconds 500"
        )
    )
)

if "!READY!"=="0" (
    echo [ERROR] Server did not become ready in time. Check .faceprint\backend.err.log
    pause
    exit /b 1
)

echo Opening Faceprint in your default browser...
start "" "http://127.0.0.1:8000/"
echo.
echo Faceprint is running locally at http://127.0.0.1:8000/
echo Run scripts\stop.bat to shut down cleanly.
exit /b 0
