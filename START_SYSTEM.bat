@echo off
echo ================================================================
echo  NEURO APEX F1 COPILOT - SYSTEM STARTUP
echo ================================================================
echo.

REM Start Backend Server
echo [1/2] Starting Backend Server...
start "Backend" cmd /k "cd /d "%~dp0backend" && python -m uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload"
echo Backend started
echo.

REM Wait for backend
timeout /t 5 /nobreak >nul

REM Start Frontend Server (disable auto browser opening)
echo [2/2] Starting Frontend Server...
start "Frontend" cmd /k "cd /d "%~dp0frontend" && set BROWSER=none && npm run dev"
echo Frontend started
echo.

REM Wait for servers to be fully ready
echo Waiting for servers to start (20 seconds)...
timeout /t 20 /nobreak >nul

REM Open browser ONCE from batch file
echo Opening browser...
start http://localhost:3000

echo.
echo ================================================================
echo  SYSTEM READY!
echo ================================================================
echo  Frontend: http://localhost:3000
echo  Backend:  http://localhost:8000
echo  API Docs: http://localhost:8000/docs
echo ================================================================
echo.
echo Browser opened. You can close this window.
timeout /t 3 >nul
