@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%TEMP%\poker_solver_v2"
if not exist "%PYTHONPATH%\scipy-1.15.3.dist-info" python -m pip install --target "%PYTHONPATH%" scipy==1.15.3 numpy==2.2.6 --only-binary=:all: --index-url https://pypi.org/simple
if errorlevel 1 exit /b 1
python solve_restricted_river.py
