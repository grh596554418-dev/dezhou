@echo off
setlocal
cd /d "%~dp0"
python position6.py || exit /b 1
python check_position6.py || exit /b 1
