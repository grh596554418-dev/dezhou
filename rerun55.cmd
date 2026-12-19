@echo off
setlocal
cd /d "%~dp0"
python squid55.py || exit /b 1
python -X utf8 verify55.py || exit /b 1
