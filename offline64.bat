@echo off
setlocal
set "LIB62=%USERPROFILE%\Documents\Codex\2026-12-01\referenced-chatgpt-conversation-this-is-an\lp52"
if exist "%LIB62%\scipy\__init__.py" set "PYTHONPATH=%LIB62%;%PYTHONPATH%"
if "%~1"=="" (
  echo Usage: offline64.bat snapshot.json [pilot] [max_per_run] [epsilon_chips]
  exit /b 2
)
set "FILE62=%~f1"
set "N62=%~2"
if not defined N62 set "N62=1024"
set "CAP63=%~3"
if not defined CAP63 set "CAP63=8192"
set "EPS64=%~4"
if not defined EPS64 set "EPS64=0.30"
cd /d "%~dp0"
python -B -X utf8 -m poker_ai_pro.retrieval58 "%FILE62%" --generalize --review --epsilon "%EPS64%" --samples "%N62%" --max-samples "%CAP63%"
exit /b %errorlevel%
