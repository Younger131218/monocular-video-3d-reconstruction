@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PIP_NO_INDEX=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_PROXY=127.0.0.1,localhost"

if exist "%ROOT%\runtime\python.exe" (
    "%ROOT%\runtime\python.exe" -B -u "%ROOT%\app\integrated.py" service %*
) else (
    py -3.11 -B -u "%ROOT%\app\integrated.py" service %*
)
set "EXITCODE=%ERRORLEVEL%"
echo.
echo 退出码: %EXITCODE%
echo.
pause
exit /b %EXITCODE%
