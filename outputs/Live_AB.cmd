@echo off
setlocal
call "%~dp0facetracker\find_python.cmd" || exit /b 1
start "" "%MH_AB_PYTHONW%" -B -u "%~dp0facetracker\live_ab.py" %*
