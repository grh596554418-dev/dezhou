@echo off
setlocal
cd /d "%~dp0"
python study51.py || exit /b 1
python study53.py || exit /b 1
python verify5.py || exit /b 1
python interactive5.py || exit /b 1
python verify_interactive5.py || exit /b 1
python seven5.py || exit /b 1
