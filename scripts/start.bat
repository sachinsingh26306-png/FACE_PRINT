@echo off
setlocal
cd /d "%~dp0\.."

if not exist "backend\.venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run scripts\setup.bat first.
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend dependencies not found. Run scripts\setup.bat first.
    exit /b 1
)

if not exist ".faceprint" mkdir ".faceprint"

echo Starting FACEPRINT backend on http://127.0.0.1:8000 ...
powershell -NoProfile -Command "$p = Start-Process -FilePath '%CD%\backend\.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory '%CD%\backend' -WindowStyle Hidden -PassThru -RedirectStandardOutput '%CD%\.faceprint\backend.out.log' -RedirectStandardError '%CD%\.faceprint\backend.err.log'; $p.Id | Set-Content '%CD%\.faceprint\backend.pid'"

echo Starting FACEPRINT frontend on http://127.0.0.1:5173 ...
powershell -NoProfile -Command "$p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','npm run dev' -WorkingDirectory '%CD%\frontend' -WindowStyle Hidden -PassThru -RedirectStandardOutput '%CD%\.faceprint\frontend.out.log' -RedirectStandardError '%CD%\.faceprint\frontend.err.log'; $p.Id | Set-Content '%CD%\.faceprint\frontend.pid'"

powershell -NoProfile -Command "Start-Sleep -Seconds 2"
echo.
echo FACEPRINT is starting in the background:
echo   Frontend: http://127.0.0.1:5173
echo   Backend:  http://127.0.0.1:8000/api/health
echo   Logs:     .faceprint\
echo.
echo Run scripts\stop.bat to stop both processes cleanly.
exit /b 0
