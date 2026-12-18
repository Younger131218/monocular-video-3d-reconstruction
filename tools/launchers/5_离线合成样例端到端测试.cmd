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

for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "STAMP=%%T"
if not exist "%ROOT%\jobs" mkdir "%ROOT%\jobs"
set "FIXTURE=%ROOT%\jobs\selftest_fixture_%STAMP%"
set "CPU_OUT=%ROOT%\jobs\selftest_cpu_%STAMP%"

echo [1/3] 生成本地合成测试视频 orbit.avi (完全离线，无需外部素材)...
call :run_py "%ROOT%\history\00-bench\samples.py" "%FIXTURE%"
if errorlevel 1 goto :fail

echo [2/3] 运行 CPU 通用端到端重建测试...
call :run_py "%ROOT%\app\run.py" video "%FIXTURE%\orbit.avi" --out "%CPU_OUT%"
if errorlevel 1 goto :fail

echo [3/3] 校验导出的 OBJ + MTL + PNG 结构完整性...
call :run_py "%ROOT%\app\validate.py" "%CPU_OUT%\model"
if errorlevel 1 goto :fail

echo.
echo [PASS] 离线端到端重建与 OBJ 校验全部通过！
echo 测试成品: %CPU_OUT%\model\roof.obj
echo.
pause
exit /b 0

:run_py
if exist "%ROOT%\runtime\python.exe" (
    "%ROOT%\runtime\python.exe" -B -u %*
) else (
    py -3.11 -B -u %*
)
exit /b %ERRORLEVEL%

:fail
set "EXITCODE=%ERRORLEVEL%"
echo.
echo [FAIL] 离线端到端测试失败，退出码: %EXITCODE%
echo.
pause
exit /b %EXITCODE%
