@echo off
setlocal
cd /d "%~dp0"
python wide_multi.py || exit /b 1
python verify_wide.py || exit /b 1
