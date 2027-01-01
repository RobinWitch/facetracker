@echo off
setlocal
call "%~dp0facetracker\find_python.cmd" || exit /b 1
"%MH_AB_PYTHON%" -B -u "%~dp0facetracker\check_env.py" %*
set "code=%errorlevel%"
if not defined AB_BATCH pause
exit /b %code%
