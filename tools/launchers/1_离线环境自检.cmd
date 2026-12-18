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

if exist "%ROOT%\runtime\python.exe" (
    "%ROOT%\runtime\python.exe" -B -u "%ROOT%\app\env_check.py" %*
) else (
    py -3.11 -B -u "%ROOT%\app\env_check.py" %*
)
set "EXITCODE=%ERRORLEVEL%"
echo.
if "%EXITCODE%"=="0" (
    echo [完成] 整合版离线运行环境与全部 38 项单测自检通过。
) else (
    echo [异常] 自检返回退出码 %EXITCODE%，请查看上方输出信息。
)
echo.
pause
exit /b %EXITCODE%
