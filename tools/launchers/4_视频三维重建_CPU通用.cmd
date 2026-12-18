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

set "VIDEO=%~1"
if "%VIDEO%"=="" (
    echo === 单目视频三维重建 (CPU 通用模式，无需 NVIDIA 显卡) ===
    echo 提示：可直接将本地视频文件拖拽到本脚本图标上运行，或在下方输入/拖入视频路径。
    echo.
    set /p "VIDEO=请输入视频文件完整路径: "
)
set "VIDEO=%VIDEO:"=%"
if "%VIDEO%"=="" (
    echo [错误] 未提供视频路径。
    pause
    exit /b 1
)
if not exist "%VIDEO%" (
    echo [错误] 找不到视频文件: %VIDEO%
    pause
    exit /b 1
)

for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "STAMP=%%T"
if not exist "%ROOT%\jobs" mkdir "%ROOT%\jobs"
set "JOB=%ROOT%\jobs\cpu_video_%STAMP%"

echo.
echo 输入视频: %VIDEO%
echo 输出目录: %JOB%
echo.

if exist "%ROOT%\runtime\python.exe" (
    "%ROOT%\runtime\python.exe" -B -u "%ROOT%\app\run.py" video "%VIDEO%" --out "%JOB%"
) else (
    py -3.11 -B -u "%ROOT%\app\run.py" video "%VIDEO%" --out "%JOB%"
)
set "EXITCODE=%ERRORLEVEL%"
echo.
echo 任务结束，退出码: %EXITCODE%
echo 输出目录: %JOB%
echo 产物位置: %JOB%\model\roof.obj
echo.
pause
exit /b %EXITCODE%
