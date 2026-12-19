@echo off
setlocal
cd /d "%~dp0"
python -X utf8 scan58_final.py || exit /b 1
python -X utf8 verify_tier58.py || exit /b 1
