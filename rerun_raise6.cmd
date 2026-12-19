@echo off
setlocal
cd /d "%~dp0"
python raise6.py || exit /b 1
python -X utf8 verify_raise6.py || exit /b 1
