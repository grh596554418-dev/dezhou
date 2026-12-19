@echo off
setlocal
cd /d "%~dp0.."
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
python -m unittest tests.test_research56 verify57 verify_long6 lab9.test_solver || exit /b 1
python lab9\independent.py || exit /b 1
python lab9\kuhn.py || exit /b 1
python lab9\pre.py || exit /b 1
python lab9\test_pre.py || exit /b 1
for %%i in (3 4 5) do (
 python -m lab9.post %%i --samples 512 --out lab9\results\post%%i.json || exit /b 1
)
python squid_long6.py || exit /b 1
python lab9\catalog9.py build || exit /b 1
python lab9\catalog9.py build || exit /b 1
python lab9\catalog9.py evaluate || exit /b 1
python lab9\audit9.py || exit /b 1
python lab9\check9.py || exit /b 1
