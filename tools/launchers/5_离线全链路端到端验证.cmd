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

echo === 离线全链路端到端验证 (阶段1融合 + 阶段2贴图优化 + 阶段3几何补面 + 阶段4报告校验) ===
echo 无需任何外部视频或服务，本地生成 36 帧合成样例自动验收全链路。
echo.

if exist "%ROOT%\runtime\python.exe" (
    "%ROOT%\runtime\python.exe" -B -u "%ROOT%\app\integrated.py" npz --demo %*
) else (
    py -3.11 -B -u "%ROOT%\app\integrated.py" npz --demo %*
)
set "EXITCODE=%ERRORLEVEL%"
echo.
if "%EXITCODE%"=="0" (
    echo [PASS] 离线全链路端到端整合验证通过！
) else (
    echo [FAIL] 离线全链路端到端验证失败，退出码: %EXITCODE%
)
echo.
pause
exit /b %EXITCODE%
