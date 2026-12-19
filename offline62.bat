@echo off
setlocal
set "LIB62=%USERPROFILE%\Documents\Codex\2026-12-01\referenced-chatgpt-conversation-this-is-an\lp52"
if exist "%LIB62%\scipy\__init__.py" set "PYTHONPATH=%LIB62%;%PYTHONPATH%"
if "%~1"=="" (
  echo Usage: offline62.bat snapshot.json [draws]
  exit /b 2
)
set "FILE62=%~f1"
set "N62=%~2"
if not defined N62 set "N62=1024"
cd /d "%~dp0"
python -B -X utf8 -m poker_ai_pro.retrieval58 "%FILE62%" --generalize --samples "%N62%"
exit /b %errorlevel%
