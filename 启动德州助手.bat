@echo off
cd /d "%~dp0"
python "%~dp0poker_assistant.py" %*
if errorlevel 1 pause
