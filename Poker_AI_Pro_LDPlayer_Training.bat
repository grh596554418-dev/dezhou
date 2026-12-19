@echo off
setlocal
cd /d "%~dp0"
set "TRAINING_PYTHON=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%TRAINING_PYTHON%" set "TRAINING_PYTHON=python.exe"
"%TRAINING_PYTHON%" -m poker_ai_pro.offline_review --ldplayer --ldplayer-training
if errorlevel 1 pause
