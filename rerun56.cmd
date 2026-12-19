@echo off
setlocal
cd /d "%~dp0"
python research56.py build || exit /b 1
python -m unittest tests.test_research56 || exit /b 1
python report56.py
