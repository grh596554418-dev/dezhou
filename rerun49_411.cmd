@echo off
setlocal
cd /d "%~dp0"
python research49.py || exit /b 1
python hidden410.py || exit /b 1
python verify49_411.py || exit /b 1
python exact411.py || exit /b 1
python verify411_exact.py || exit /b 1
