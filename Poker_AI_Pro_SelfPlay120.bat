@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "TRAINING_PYTHON=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%TRAINING_PYTHON%" goto run
set "TRAINING_PYTHON=python.exe"
python.exe -V >nul 2>&1
if not errorlevel 1 goto run
py -3 -B -X utf8 -m poker_ai_pro.console120 %*
goto finish
:run
"%TRAINING_PYTHON%" -B -X utf8 -m poker_ai_pro.console120 %*
:finish
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
