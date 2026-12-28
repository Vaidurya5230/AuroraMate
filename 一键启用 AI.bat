@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
echo.
echo   AuroraMate AI Setup
echo   Installing dependencies and downloading ONNX models...
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "tools\setup_ai.py" %*
) else (
    where uv >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] uv not found. Install uv first:
        echo   powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 ^| iex"
        pause
        exit /b 1
    )
    uv venv ".venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" "tools\setup_ai.py" %*
)
echo.
pause
