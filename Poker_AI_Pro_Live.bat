@echo off
cd /d "%~dp0"
if "%~1"=="" goto training
python -m poker_ai_pro.offline_review --desktop %*
if errorlevel 1 pause
exit /b %errorlevel%

:training
call "%~dp0Poker_AI_Pro_LDPlayer_Training.bat"
exit /b %errorlevel%
