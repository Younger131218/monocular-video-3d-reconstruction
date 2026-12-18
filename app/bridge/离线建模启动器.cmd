@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\..") do set "REPO_ROOT=%%~fI"

set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "PIP_NO_INDEX=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "NO_PROXY=127.0.0.1,localhost"

set "PY_CMD="
set "PY_ISO="

if exist "%REPO_ROOT%\runtime\python.exe" (
    set "PY_CMD=%REPO_ROOT%\runtime\python.exe"
    if exist "%REPO_ROOT%\runtime\python311._pth" set "PY_ISO=-I"
) else if exist "%REPO_ROOT%\.venv\Scripts\python.exe" (
    set "PY_CMD=%REPO_ROOT%\.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul
    if !errorlevel! equ 0 (
        set "PY_CMD=py"
        set "PY_ISO=-3.11"
    ) else (
        set "PY_CMD=python"
    )
)

"%PY_CMD%" %PY_ISO% -B -u -X utf8 "%SCRIPT_DIR%launcher.py" %*
set "EXIT_CODE=%errorlevel%"

if "%BRIDGE_NO_PAUSE%"=="" pause
exit /b %EXIT_CODE%
