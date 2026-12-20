@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   根据 brand.json 重新生成启动画面和图标
echo ============================================
echo.
.venv\Scripts\python.exe samples\make_brand.py
echo.
if errorlevel 1 (
    echo 生成失败，请检查 brand.json 格式是否正确。
) else (
    echo 完成！重启程序即可看到新的启动画面。
)
echo.
pause
