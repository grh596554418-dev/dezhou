@echo off
setlocal
cd /d "%~dp0"
python replay57.py || exit /b 1
python verify57.py || exit /b 1
