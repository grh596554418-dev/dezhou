@echo off
setlocal
cd /d "%~dp0"
python research47.py || exit /b 1
python research48.py || exit /b 1
python verify4748.py || exit /b 1
python -m unittest tests.test_research4748 tests.test_preflop_study
