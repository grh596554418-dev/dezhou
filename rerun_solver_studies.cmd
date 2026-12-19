@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%TEMP%\poker_solver_v2"
if not exist "%PYTHONPATH%\scipy-1.15.3.dist-info" python -m pip install --target "%PYTHONPATH%" --only-binary=:all: --index-url https://pypi.org/simple -r solver_requirements.txt
if errorlevel 1 exit /b 1
python -c "import scipy,numpy;assert scipy.__version__=='1.15.3' and numpy.__version__=='2.2.6'"
if errorlevel 1 exit /b 1
python solve_restricted_river.py
if errorlevel 1 exit /b 1
python solve_three_seat.py
if errorlevel 1 exit /b 1
python verify_a1122_exact.py
