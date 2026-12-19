@echo off
cd /d "%~dp0"
python -m poker_ai_pro.offline_review.training %*
if errorlevel 1 pause
