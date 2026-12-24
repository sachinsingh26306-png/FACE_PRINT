@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo Stopping Faceprint processes safely...

if exist ".faceprint\backend.pid" (
    set /p BACKEND_PID=<".faceprint\backend.pid"
    if defined BACKEND_PID (
        rem Send graceful Ctrl+C / close signal only if PID belongs to Faceprint uvicorn
        powershell -NoProfile -Command "$proc = Get-CimInstance Win32_Process -Filter \"ProcessId=!BACKEND_PID!\" -ErrorAction SilentlyContinue; if ($proc -and $proc.CommandLine -match 'app\.main:app') { Stop-Process -Id !BACKEND_PID! -ErrorAction SilentlyContinue; Start-Sleep -Milliseconds 800; if (Get-Process -Id !BACKEND_PID! -ErrorAction SilentlyContinue) { taskkill /PID !BACKEND_PID! /T /F | Out-Null } }"
    )
    del /q ".faceprint\backend.pid" >nul 2>&1
    echo   Backend stopped.
) else (
    echo   No backend PID file found.
)

if exist ".faceprint\frontend.pid" (
    set /p FRONTEND_PID=<".faceprint\frontend.pid"
    if defined FRONTEND_PID (
        powershell -NoProfile -Command "$proc = Get-CimInstance Win32_Process -Filter \"ProcessId=!FRONTEND_PID!\" -ErrorAction SilentlyContinue; if ($proc -and $proc.CommandLine -match 'npm|vite') { taskkill /PID !FRONTEND_PID! /T /F | Out-Null }"
    )
    del /q ".faceprint\frontend.pid" >nul 2>&1
    echo   Frontend dev server stopped.
) else (
    echo   No frontend dev PID file found.
)

echo Done.
exit /b 0
