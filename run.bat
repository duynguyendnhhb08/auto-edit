@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   AutoEdit Studio - Hoc Mau Goc / Sub Nhat / Clip ^<8s / CapCut Pro
echo ============================================================
".venv\Scripts\python.exe" app.py
pause
