@echo off
setlocal
call "%~dp0facetracker\find_python.cmd" || exit /b 1
if "%~1"=="" goto help
"%MH_AB_PYTHON%" -B -u "%~dp0facetracker\export.py" %*
goto finish
:help
"%MH_AB_PYTHON%" -B -u "%~dp0facetracker\export.py" --help
:finish
set "code=%errorlevel%"
if not defined AB_BATCH pause
exit /b %code%
